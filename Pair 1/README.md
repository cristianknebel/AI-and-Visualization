Students:
Cristian Knebel: K52104480
Alexander Strasser: K1408428

## Vis4AI (`Pair 1/Vis4AI/`)
- Install dependencies: `pip install -r requirements.txt`
- Run unit tests: `python -m pytest test_spray.py`
- Regenerate all 6 figures: `python spray.py` (reads `../AI4Vis/cache_at_au/` + `gradcam_output/`; downloads `openai/clip-vit-base-patch32` on first run unless `MAKE_TOKENIZER_CHECK = False`)
