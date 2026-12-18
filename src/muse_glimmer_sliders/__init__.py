"""Muse Glimmer 1.5 adapter for HyperGAN Particle Sliders."""

MODEL = "muse-glimmer-1.5-30b"


def main(argv=None):
    from particle_sliders_vibe.text_cli import main as text_main

    return text_main(argv, model=MODEL)
