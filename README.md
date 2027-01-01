# Recall: a semantic codec for lectures

**Team Astra, IIITDM Kurnool** · G. Aryan Rajesh, A. Manoj Kumar, G. Deepak Desai
SIC GenAI Hackathon, Problem 3: Semantic Media Codec

Recall turns a recorded lecture into a small package of *meaning*: the slides, the speech, a timed transcript, one picture of the
speaker and compact motion data. A separate decoder rebuilds a continuous, playable lecture from that package alone.

## How it works

| Step | What happens |
|---|---|
| Slides | Each slide state is stored losslessly; later slides store only the regions that changed |
| Speech | Original voice as 16 kbps Opus, with a word-timed transcript from faster-whisper |
| Speaker | One reference image; mouth motion for every frame; head pose and expression only at chosen samples |
| **Allocation** | The encoder previews its own motion reconstruction and spends the remaining bytes where the error matters most |
| Decoder | Rebuilds slides, animates the speaker with LivePortrait, restores the speech |

**Our contribution** is the allocation loop. It weights reconstruction error by semantic importance: slide changes, key words, numbers,
negations, vocal emphasis and pauses. If a budget is too small for the slides and speech, Recall reports the minimum size and drops nothing.

**[Interactive website](index.html):** download the repository and open `index.html`. It plays the original and rebuilt lectures together, and needs no installation.

**Live demo:** `streamlit run app.py` (or double-click `live_demo.bat` on Windows) opens a page where you upload your own lecture, get the `.recall` file and watch the rebuilt video.

## Results

![Motion error at important moments](results/allocation_error.png)
![Size against quality](results/size_quality.png)
![Allocation timeline](results/query_optimization_timeline.png)

Full numbers are in the [technical report](docs/REPORT.md) and [`results/`](results). Two clips were used for tuning and three other clips for testing.

**See also:** [slides](Recall_Team_Astra.pptx) ([PDF](Recall_Team_Astra.pdf)) · [demo video](Recall_Demo.mp4) · [proposal](proposal/recall_proposal.tex)

## Run it

Needs Python 3.10+, an NVIDIA GPU with 6 GB or more, and Git.

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python scripts/setup_models.py

python -m recall encode clips/originals/query_optimization.mp4 lecture.recall --box 982,0,298,168 --budget 462000
python -m recall inspect lecture.recall
python -m recall decode lecture.recall rebuilt.mp4
```

`--slide-quality 90` makes a smaller package with near-lossless slides. `--method uniform` and `--method reconstruction` select the baselines.

```bash
python -m unittest discover tests                    # fast tests, no GPU
python scripts/analyse_clips.py                      # analysis and codec baselines
python scripts/evaluate.py query_optimization theatre_registers oracle_migration
python scripts/figures.py
python scripts/make_site.py                          # website data, then open index.html
streamlit run app.py                                 # live demo: upload a lecture, get the package and rebuilt video
```

## Limits

- Fixed layout only: one mostly front-facing speaker in a fixed box. The box is found automatically; check it, or give it with `--box`. Hands and moving cameras are not reproduced.
- Decoding is offline: about 2.5 times the video length on an RTX 4070 Laptop GPU.
- AV1 can reach smaller files than Recall, with lower face quality, and keeps head pose more exactly at similar sizes.
- Lip and pose scores use LivePortrait's own motion extractor, which may favour Recall. Identity uses a separate model (SFace).
- Model weights are shared and are not counted in package size.

## Credits and responsible use

- **Clips:** excerpts from [FOSDEM 2021](https://video.fosdem.org/2021/) recordings, [CC BY 2.0 BE](https://creativecommons.org/licenses/by/2.0/be/deed.en), trimmed and
  re-encoded. Sources are listed in [`clips/clips.json`](clips/clips.json).
- **Models:** [LivePortrait](https://github.com/KwaiVGI/LivePortrait) (MIT), faster-whisper (MIT), YuNet (MIT) and SFace (Apache 2.0) from OpenCV Zoo.
  We do not use LivePortrait's InsightFace detector, whose models are for non-commercial research only.
- **The speakers in `demo/` are AI reconstructions.** They replay the original talk and do not make anyone say or do something new. Speakers and FOSDEM do not endorse this project.
