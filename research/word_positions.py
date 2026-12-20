"""Count exact teacher prefixes in frozen text observations. No generation or scoring."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from particle_sliders_vibe import file_digest, read_json
from transformers import AutoTokenizer

from muse_glimmer_sliders import native
from muse_glimmer_sliders.backend import ANSWER_HEADER, MuseGlimmer

if __package__:
    from .trajectory import histories, openings, standard
else:
    from trajectory import histories, openings, standard


def locate(tokenizer, reply, word):
    """Return the full raw prefix before the first visible token of the word."""
    if reply["finish_reason"] != "stop" or not reply["tokens"]:
        raise ValueError("Expected a complete reply")
    tokens = reply["tokens"][:-1]
    special = set(tokenizer.all_special_ids)
    start = max((i + 1 for i, t in enumerate(tokens) if t in special), default=0)
    if start:
        boundary = tokenizer.encode("<|eom|>" + ANSWER_HEADER, add_special_tokens=False)
        if tokens[:start][-len(boundary) :] != boundary:
            raise ValueError("No verified final answer boundary")
    # Do not decode preceding messages. Their IDs still count toward the exact
    # teacher history seen by the optimizer, including the answer header.
    text = tokenizer.decode(tokens[start:], skip_special_tokens=True)
    if not text.strip() or text.strip() != reply["text"]:
        raise ValueError("Expected a matching visible reply")
    match = re.search(r"\b" + re.escape(word) + r"\b", text, re.IGNORECASE)
    if match is None:
        return None
    for i in range(start, len(tokens)):
        prefix = tokenizer.decode(tokens[start : i + 1], skip_special_tokens=True)
        if len(prefix) > match.start() and text.startswith(prefix):
            return tuple(tokens[:i])
    raise ValueError("Could not align the word to its token prefix")


def indexed_rows(host, pairs, rows):
    """Map each exact prefix to its stored row, preserving optimizer order."""
    buckets = {}
    for pair in pairs:
        key = tuple(MuseGlimmer.encode(host, pair["prompt"]).tolist()[0])
        if key in buckets:
            raise ValueError("Duplicate neutral input")
        target = tuple(
            MuseGlimmer.encode(host, pair["prompt"], pair["cue"]).tolist()[0]
        )
        buckets[key] = (target, {})
    for index, prepared in enumerate(rows):
        row = prepared.row
        suffix = tuple(row.latent.tolist()[0])
        n, p = (tuple(t.tolist()[0]) for t in (row.neutral, row.positive))
        plain = n[: len(n) - len(suffix)]
        if plain not in buckets:
            raise ValueError("Unknown frozen prompt")
        target, observations = buckets[plain]
        if n != plain + suffix or p != target + suffix or suffix in observations:
            raise ValueError("Different or duplicate continuation history")
        observations[suffix] = index
    if any(not seen for _, seen in buckets.values()):
        raise ValueError("Missing training examples")
    return [seen for _, seen in buckets.values()]


def match_rows(host, pairs, rows):
    """Recover the actual histories from both saved input branches."""
    return [set(seen) for seen in indexed_rows(host, pairs, rows)]


def draw_counts(tokenizer, pairs, indices, word, metrics):
    """Count draws at each decision, including overlap between categories."""
    groups = {"first": set(), "first_difference": set(), "first_word_use": set()}
    for pair, index in zip(pairs, indices, strict=True):
        p, n = (pair[k]["tokens"] for k in ("positive", "neutral"))
        change = next(
            (tuple(p[:i]) for i, (a, b) in enumerate(zip(p, n)) if a != b), None
        )
        word_prefix = locate(tokenizer, pair["positive"], word)
        for key, prefix in (
            ("first", ()),
            ("first_difference", change),
            ("first_word_use", word_prefix),
        ):
            if prefix in index:
                groups[key].add(index[prefix])
    samples = {
        phase: Counter(i for row in metrics[1:] for i in row[phase + "_rows"])
        for phase in ("g", "d")
    }
    return {
        key: {
            "positions": len(rows),
            "generator": sum(samples["g"][i] for i in rows),
            "critic": sum(samples["d"][i] for i in rows),
        }
        for key, rows in groups.items()
    }


def count(tokenizer, pairs, saved, word):
    offsets = Counter()
    coverage = {"frozen": 0, "standard": 0, "sparse": 0, "consecutive": 0}
    for pair, actual in zip(pairs, saved, strict=True):
        prefix = locate(tokenizer, pair["positive"], word)
        if prefix is None:
            continue
        offsets[len(prefix)] += 1
        coverage["frozen"] += prefix in actual
        coverage["standard"] += prefix in standard(pair)
        coverage["sparse"] += prefix in histories(pair)
        coverage["consecutive"] += prefix in openings(pair)
    return {
        "pairs": len(pairs),
        "word": word,
        "containing_word": sum(offsets.values()),
        "first_token_offset": dict(sorted(offsets.items())),
        "matching_prefixes": coverage,
    }


def load_observations(fit, snapshot, *, indexed=False):
    teachers = read_json(fit / "teachers.json")
    rows = native._rows({"frozen_source": fit, "vibe": teachers["vibe"]})
    pairs = teachers["qualified"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    host = SimpleNamespace(device="cpu", tokenizer=tokenizer)
    reader = indexed_rows if indexed else match_rows
    return tokenizer, pairs, reader(host, pairs, rows)


def verify_observations(fit, snapshot, policy):
    """Reject silently ignored worker settings, even if the row counts agree."""
    policies = {"standard": standard, "consecutive": openings}
    if policy not in policies or snapshot is None:
        raise ValueError("Expected a local snapshot and a supported teaching policy")
    _, pairs, actual = load_observations(fit, snapshot)
    if not pairs or actual != [set(policies[policy](pair)) for pair in pairs]:
        raise ValueError("Frozen inputs differ from the planned teaching positions")
    return sum(map(len, actual))


def audit(fit, snapshot, word, *, draws=False):
    tokenizer, pairs, saved = load_observations(fit, snapshot, indexed=draws)
    result = count(tokenizer, pairs, saved, word)
    if draws:
        from runpy import run_path

        helper = (
            Path(__file__).resolve().parents[1]
            / "skills/add-particle-slider-model/scripts/check_text_binding.py"
        )
        check = run_path(str(helper))["check_fit"]
        meta = read_json(fit / "fit-complete.json")["fit"]
        trace = check(fit, meta, file_digest(fit / "trained.safetensors"))
        metrics = [
            json.loads(line)
            for line in (fit / "metrics.jsonl").read_text().splitlines()
        ]
        result["updates"] = trace["updates"]
        result["draws_per_network"] = trace["g"]["draws"]
        result["draws"] = draw_counts(tokenizer, pairs, saved, word, metrics)
    return {"observations": sum(map(len, saved)), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--word", required=True)
    parser.add_argument(
        "--draws",
        action="store_true",
        help="Verify the complete optimizer run and count actual visits",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.fit, args.snapshot, args.word, draws=args.draws), indent=2
        )
    )
