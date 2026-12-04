# Documentation

These pages explain how the project runs and how its results are checked. More pages (setup, data, pipeline and method) arrive together with their code.

| Page | Read it to |
| --- | --- |
| [Pilot protocol](pilot_protocol.md) | see how the pilot runs and how its result is read |
| [Pilot analysis](pilot_analysis.md) | see how the pilot's test scores become its AUROCs, differences, intervals and outcome |
| [Pilot diagnostics and power](pilot_diagnostics.md) | see how the gain-term summary, the pooled-encoder probe and the main study's power are computed after the pilot's result |
| [Pilot follow-up checks](pilot_followup.md) | see the three checks that follow the pilot's result, each with its rules and its reading fixed in advance: the voice model, CPG without its reference and the second pilot |
| [Engineering conventions](engineering_conventions.md) | write code, configs, jobs, commits and docs in the project's style |

The thesis gives the motivation, the related work and the complete study design.

## Glossary

| Term | Meaning |
| --- | --- |
| Adapter | The small network in Voxtral that maps the audio encoder's output into the language model's input space. It trains at a low learning rate. |
| Affect model | A speech model that rates how aroused, dominant and positive a voice sounds (arousal, dominance and valence). The voice model of the follow-up checks uses the wav2vec 2.0 model of Wagner et al. 2023 for 6 of its measures. |
| Arm | One recipe that is compared: zero-shot (no training), B0, B1 or CPG. The follow-up checks add `cpg_noref`. |
| ASR | Automatic speech recognition: software that turns speech into text. |
| AUROC | The chance that a random PHQ-8-positive participant scores higher than a random PHQ-8-negative one. 0.5 is chance. |
| B0 | Standard LoRA fine-tuning on the original audio (`x0`). |
| B1 | Fine-tuning on `x0`, `x1` and `x2` with cross-entropy only (gain weight 0). |
| Bag | Four segments of one participant. The gain term is computed per bag. |
| Bootstrap | A way to see how much a number depends on who took part. The participants are drawn again with replacement, within each PHQ-8 class, many times (10,000 in the pilot), and the number is computed again on each draw. A participant drawn twice counts twice. |
| Cache | The frozen encoder's output, saved once per segment and view, in fp16, before the adapter. |
| Chunk | 30 s of audio, the most that Voxtral's audio encoder reads at once. Each clip is padded with silence to a whole number of chunks, so a clip of 37.4 s fills two. The encoder turns each chunk into 1,500 vectors. |
| CPG | Counterfactual paralinguistic gain: B1 plus the gain term. "Paralinguistic" means everything in speech beyond the words, such as pitch, timing, loudness and voice quality. |
| `cpg_noref` | CPG without the reference in its gain: G_b = (2y − 1)·ẑ0, so the hinge asks only that the real clip's bag score clears the margin. One of the pilot's follow-up checks. |
| CV | Cross-validation: train on some folds, test on the one left out, and repeat. |
| eGeMAPS | A standard set of 88 voice measures, such as pitch, loudness and their variability, computed with opensmile. The checks of `x1` use them. |
| Epoch | One pass of the bag sampler. Each participant offers at most 16 segments, those used least often so far, as whole bags; the epoch ends when a class has fewer than 2 bags left, and the segments left over wait for a later epoch. The pilot trains 3 epochs. |
| Fold, round, run | A fold is one fifth of the participants. A round is one partition into five folds. A run (or fold-run) trains on four folds and tests on the fifth. |
| Gain (G_b) | How much more correct the model is on the real audio than on the words alone, within one bag. |
| Hinge active | G_b is below the margin m, so the gain term pushes in this bag. |
| ICC | Intraclass correlation. The checks of `x1` use ICC(C,1), the Shrout–Fleiss ICC(3,1): how closely a voice measure on `x1` follows the same measure on `x0`, segment by segment. 1 means it follows exactly, apart from a constant shift; 0 or less means not at all. |
| Inner validation | Participants of a training fold who are held out before training and never train. The second pilot holds out 15% of each training fold, and their scores choose each run's stopping point. |
| Leakage AUROC | How well a text classifier, trained on other participants' words, predicts the label from the ASR output of a view. 0.5 is chance. |
| Logit | The model's raw score for a token before it is turned into a probability. |
| LoRA | Low-rank adaptation: small trainable matrices added to the frozen weight matrices of the language model. |
| Muffled clip | `x2`: the original clip through a 400 Hz low-pass filter, part by part. Pitch, loudness and timing stay; most words become unclear. |
| Own gap | The time from the end of a participant turn to the start of the participant's next turn, where no interviewer turn lies between them. One of the voice model's timing measures; the clips do not hold it. |
| Original clip | `x0`: the parts of a segment, cut from the session recording at their word times and joined by 300 ms of silence. |
| Participant | One interviewed person, with one interview session. Some pages say person. |
| Participant score | The mean of z over all of a participant's segments. |
| Part | A run of a segment's words from one transcript line with nothing cut out between them, and their audio. In a clip, parts are joined by 300 ms of silence. |
| Percentile interval | An interval read from the bootstrap's values: the 80% interval runs from their 10th to their 90th percentile, the 95% interval from the 2.5th to the 97.5th. The pilot uses NumPy's linear percentiles. |
| PHQ-8 | An eight-item depression questionnaire. A total of 10 or more is the positive label here. |
| Pooled-encoder probe | A probe of Voxtral's frozen audio encoder. Each segment's encoder output is pooled into one vector of 2,560 features: the mean and the standard deviation of each of its 1,280 numbers over the vectors inside the segment's parts. A simple linear model trained on these features tests whether a voice measure or the label can be read from them. It changes nothing in Voxtral. The pilot's diagnostics run it on `x0`, `x2` and `rev`. |
| Power | The chance that the main study's test says "CPG beats B0" when CPG is truly better by a given amount, the true gain. At a true gain of 0 it is the false-positive rate. The pilot's diagnostics simulate it again with the pilot's numbers. |
| R² | The share of a target's variance that a probe explains in a test fold, against that fold's own mean: 1 is perfect, 0 is no better than the mean, and it can be negative. Within gender, each gender's mean over the training rows is first taken off the target. |
| Re-voiced clip | `x1`: the segment's words read part by part by Kokoro-82M, a text-to-speech model, in a synthetic voice of the participant's gender. The words stay; the participant's voice is gone. |
| Reply delay | The time from the end of the interviewer's turn to the start of the participant's next turn; negative when the participant starts before she has finished. One of the voice model's timing measures; the clips do not hold it. |
| Reversed clip | `rev`: like the original clip, but each part is played backwards in 250 ms windows before it gets its fades, so that the words are removed (check F4). Pitch and voice quality stay. Used for testing only. |
| Run noise | The part of a participant's score that changes from one training run to the next. The power simulation models it with ρ, the correlation of an arm's scores between two runs. The paired arms share their bags, order and start, and that shared part cancels in Δ = CPG − B0, so ρ only splits the disagreement of B0 and CPG and is never an arm's repeatability. |
| Segment | Exactly 40 consecutive words of one participant, with their audio. |
| Spearman correlation | The correlation of ranks: +1 when ordering participants by one value, such as their score, gives the same order as ordering them by another, such as their PHQ-8 total; 0 when the two orders are unrelated; −1 when one is the other reversed. Tied values share their average rank. |
| Step | One update of the trained weights, from 4 bags: 2 of PHQ-8-positive participants and 2 of PHQ-8-negative ones. A step whose update the loss scaler skips still counts. |
| Stop-gradient | A value that the loss uses but that training does not change through this term. |
| Stopping point | The epoch whose saved weights a run of the second pilot keeps: the one at which the held-out participants of its training fold reach the highest AUROC on `x0`, the earlier one in a tie. |
| Study | A set of runs with one protocol: the pilot, the second pilot of the follow-up checks (`pilot2`) and, later, the main study. |
| Token | A unit of text that the language model reads or writes. "Yes" and "No" must each be one token. |
| Turn | One row of a DAIC-WOZ transcript with valid times: the interviewer or the participant speaking. Blank rows and sync markers are not turns. |
| View | One version of a segment's audio: `x0` original, `x1` re-voiced, `x2` muffled, `rev` reversed. Also called a clip version. |
| Voice model | A logistic regression from 119 voice measures per participant to the label: the 88 eGeMAPS measures, 6 measures of an affect model and 25 timing measures. It uses no audio language model. One of the pilot's follow-up checks, adapted from Perez-Toro et al. 2026. |
| Voice probe | A classifier that predicts the label from the 88 eGeMAPS measures of a view, averaged per participant and centred within each `x1` voice with means from the training participants, plus gender, trained and tested on the round-1 folds; its result is the mean of the five fold AUROCs. Its control is the same classifier on gender alone. The voice check of `x1` counts the probe only if the probe on `x0` is more than 0.05 above the control; `x1` then fails if its own probe is more than 0.05 above the control too. |
| WER | Word error rate: the words that speech recognition substitutes, deletes or inserts, divided by the words of the reference. Inserted words count too, so they can push the WER above 1. |
| Word check | The check of the views on five random segments per participant. Two ASR systems transcribe each of these segments in every view. `rev` must lose the words (check F4), `x0` is the control, and `x1` must keep the words but lose the participant's voice. |
| Words heard | The share of the reference's words that speech recognition gets right: its hits divided by the words of the reference. Unlike the WER, it ignores inserted words. The word check reports it next to its chance level, for which each output is scored against another participant's words. |
| Workspace | The storage folder on OMNI that holds all data, caches and runs. It expires unless extended. |
| z | A segment's score: logit("Yes") − logit("No"). |
