# Releases on Hugging Face

| Version | Page | Trained |
|---|---|---|
| `v0/` | `EchoForgeEF/Glaux-v0` | 2026-12-22, 8 labels, 220 photos |
| `v1/` | `EchoForgeEF/Glaux-v1` | 2026-12-28, 15 labels, 508 photos |

Each folder holds the model card (`README.md`), its pictures and the license of the base model. The models themselves stay out of git, as everywhere in this repository.

**To upload a version** (v1 here; change the number for another)

1. Make a folder `Glaux-v1` with everything in `v1/`, everything from `pi_bundle.zip`, and `GlauxModel.mlpackage` from `glaux_ipad_model.zip`.
2. In Terminal, in the folder that holds `Glaux-v1`:

   ```bash
   brew install hf
   hf auth login     # sign in as StickmanCharles, and give access to EchoForgeEF if it asks
   hf upload EchoForgeEF/Glaux-v1 ./Glaux-v1 . --private --exclude "*.DS_Store"
   ```

3. Read the page while it's private. To make it public: **Settings → Change model visibility** on the model's page. After that anyone can download it, and copies can't be taken back.

4. When a new version is public, add `new_version: EchoForgeEF/Glaux-v1` to the top block of the older version's card on Hugging Face, so its page links to the new one.

If the card is edited on Hugging Face, copy the change back here. The training photos are never uploaded, neither ours nor COCO's.
