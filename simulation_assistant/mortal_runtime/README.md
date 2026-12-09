# Mortal runtime

`source/` contains the Cargo workspace used by the [Mortal-S42 release](https://huggingface.co/haor/Mortal-S42). The encoder and executable wrapper come from [Mortal 0cff2b5](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2). The original license is included.

`model.py` comes from the same release. Maisoul changed its encoder import to load either the fixed Windows wheel or the extension built from `source/`. The model weights are stored separately under `weights/`.
