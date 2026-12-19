"""Plan or create a public HyperGAN product. Never change an existing repository."""

import argparse
import json
import re
import subprocess

OWNER = "HyperGAN"
ENDPOINT = f"orgs/{OWNER}/repos"
SUFFIXES = ("-particle-slider", "-particle-sliders")


def api(*args):
    command = ["gh", "api", "--hostname", "github.com", *args]
    return json.loads(subprocess.check_output(command, text=True))


def plan(slug, repos):
    """Count peer products only. Both existing spellings take priority."""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) or slug.endswith(SUFFIXES):
        raise ValueError("Supply a lowercase model slug without a product suffix")
    if len(slug + SUFFIXES[1]) > 100:
        raise ValueError("Product name is too long for GitHub")
    names = {slug + ending for ending in SUFFIXES}
    existing = [row for row in repos if row["name"].lower() in names]
    peers = {
        row["name"].lower()
        for row in repos
        if not row["archived"] and not row["fork"] and row["name"].lower() not in names
    }
    counts = {
        ending: sum(name.endswith(ending) for name in peers) for ending in SUFFIXES
    }
    if len(existing) > 1:
        raise ValueError("Both spellings exist. Inspect the existing products.")
    if existing:
        name = existing[0]["name"]
        status = "archived" if existing[0]["archived"] else "exists"
    else:
        if len(set(counts.values())) == 1:
            raise ValueError("No prevailing spelling. Review the peer products.")
        name = slug + max(counts, key=counts.get)
        status = "planned"
    return {
        "peers": counts,
        "name": name,
        "url": f"https://github.com/{OWNER}/{name}",
        "status": status,
    }


def run(slug, *, create=False):
    pages = api("--paginate", "--slurp", ENDPOINT + "?type=public&per_page=100")
    result = plan(slug, [repo for page in pages for repo in page])
    if create and result["status"] == "planned":
        row = api(
            "--method",
            "POST",
            ENDPOINT,
            "-f",
            "name=" + result["name"],
            "-f",
            "visibility=public",
            "-F",
            "auto_init=false",
        )
        if row["visibility"] != "public" or row["html_url"] != result["url"]:
            raise RuntimeError("Inspect the new repository before pushing files")
        result["status"] = "created"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", help="Model stem such as muse-glimmer")
    parser.add_argument(
        "--create", action="store_true", help="Create a new public repo if absent"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.slug, create=args.create), indent=2))
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
