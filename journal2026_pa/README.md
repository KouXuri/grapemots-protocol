# journal2026_pa — evidence for the Precision Agriculture article

*Identity errors and the vine-level reliability of tracking-based grape-bunch counts from multi-view UAV video*, by Xuri Kou, Wen Qiu, Musen Cheng, Taihui Liu and Hiroshi Masui (submitted to
*Precision Agriculture*, 2026). The article extends the CBDCom 2026 paper whose evidence is in
`cadence2026_1001/` and the directories it lists; nothing in those directories is changed here.

## What is here

| Path | Content |
|---|---|
| `raw/*.tar.xz*` | Per-frame outputs of every run the article uses, as written by the runs (`runs/...` paths; each file under 40 MB, 134 MB in all): the main grid of the whole-frame detectors with its controls (`fullframe_pponly_0922`), BoT-SORT and ByteTrack on the reference boxes (`oracle_cadence_1119`), StrongSORT on the real detections (`wholeframe_strongsort_1119`), and the error substitution, the OC-SORT, Deep OC-SORT and StrongSORT oracle and real-detection runs and the two BoT-SORT interventions (`error_sources_1120`), the APPLE MOTS check: five associators on the reference boxes, the detection dumps and the error substitution (`external_1122_apple`, release pa2026-r3), and the vine-level calibration with independent detectors: per fold the split, the training record, the detection dumps of the target and its two calibration vines and their counts at 15 and 1.9 Hz (`vine_calibration_1122`, release pa2026-r4; no weights), and the checks run before submission (`pa_followup_1124`, release pa2026-r5): the YOLO26m crop detectors (three seeds, the same seven folds; training records, detection dumps at five scales, replays and the error substitution at 3072 pixels), the batch-8 retrain of the crop checkpoint PathPlanning_4 seed 2 that had run at batch 4 (detection dumps, replays, substitution and per-frame records; `tools/crop_batch8_1127.py` puts it in place of the archived one in every analysis), the counts of the LettuceMOTS check with a real detector, and the queue and training logs; and the checks of the third review round (`pa_review_1128`, release pa2026-r6): the six YOLO26s sets replayed at confidence thresholds 0.25 to 0.55 (`runner/operating_points_1128.py`), Deep OC-SORT with its appearance embeddings switched off on the reference boxes (`runner/deepocsort_noemb_1128.py`), the queue logs, and the list of ownerless tracks drawn for the visual spot check (the contact sheets show GrapeMOTS frames and are not included). The crop-trained arms are `cadence2026_0919/raw/retrain.tar.gz`. |
| `results/` | Every frozen result the article cites, including `external_checks_1122.json` (APPLE MOTS and LettuceMOTS) and `lazio_oracle_1122.json` / `lazio_reference_1122.json` (AgriSORT) and `vine_calibration_1122.json` (independent detectors and the matched control on the cross-validated counts), `assa_1125.json` (HOTA, DetA and AssA of every arm), `robust_matching_1125.json` (the scoring-rule checks), `review_checks_1125.json`, `pa_followup_readout_1127.json` (the LettuceMOTS, batch-8 and YOLO26m checks, read by rules fixed before the runs), `review_checks_1128.json` (precision, exposure, merges, the interventions' AssA, re-linking, per-vine terms, exact rank tests, leave-one-vine-out summaries, positions of ownerless tracks), `review_runs_1128.json` (operating points and appearance off, read by rules fixed before the runs), `ownerless_spotcheck_1128.json` (visual labels of 40 ownerless tracks, one rater), and the claim-to-file table `claims_pa_1121.md` / `.csv` (106 rows: printed value, frozen value, file and key, tool). |
| `tools/` | The analysis scripts, run from a workspace laid out by `setup_workspace.sh`; `claims_pa_1121.py` checks every number printed in the article; `make_figures_pa119_1121.py` draws the figures from `results/` alone. |
| `runner/` | The scripts that produced the per-frame outputs on the GPU server (Ultralytics 8.4.46, BoxMOT 23.0.0): detection dumps, replay and substitution (`error_sources_1120.py`), the BoxMOT associators, the queues, and for the other datasets `oracle_external_1122.py`, `error_sources_external_1122.py` (the GrapeMOTS harness pointed at APPLE MOTS), `build_lettuce_shim_1122.py` and `queue_lazio_oracle_1122.py` (the AgriSORT grape sequences), and `queue_vine_calibration_1122.py` (one detector per target vine, trained on PP1 and three other test vines, selected on a fourth; it imports helpers from `queue_fullframe_0922.py`, `queue_pponly_controls_0922.py` and `error_sources_1120.py`), and `queue_pa_followup_1124.py` with `error_sources_lettuce_1124.py` (the checks run before submission). They need the imagery and the detector weights. |
| `cfg/` | The two BoT-SORT configurations of the interventions, each one value changed from `cfg/trackers/botsort_gmc.yaml`. |
| `figures/` | Figures 1-6 of the article (release pa2026-r7 added Fig. 1, four GrapeMOTS frames with their reference boxes, and Fig. 2, the study design and the folds; the earlier Figs 1-4 are now Figs 3-6). Fig. 1 is drawn by `tools/make_figures_pa_design_1203.py` from frames cut by `runner/extract_fig_frames_1203.py` (frame names and boxes in `results/fig1_frames_1203.json`; the frames themselves need the GrapeMOTS imagery), Fig. 2 from `results/folds_1203.json` (`runner/folds_1203.py`, the split files of the detectors), Figs 3-6 by `tools/make_figures_pa119_1121.py` from `results/` alone; FigS1 (interval bracket of the sign change per video, scale and detector set) and FigS2 (HOTA by interval; highest-HOTA against smallest-error arm) show results the article quotes in its text without a figure. |

## Detection dumps

The per-frame detections were dumped with `runner/dump_dets_0920.py`, which imports `resize_raw` and `merge_detections` from `cadence2026_0919/tools/track_grapemots_mot.py` (put both in a `tools/` folder):

    python tools/dump_dets_0920.py --weights best.pt --root GRAPEMOTS --split all --video PathPlanning_2 \
        --imgsz 3072 --conf 0.25 --out PathPlanning_2_s3072.json

`GRAPEMOTS` is the dataset laid out as `images/<split>/<video>__<frame>.png` and `tracks/<split>/<same stem>.txt` (one line per reference box: class, identity, and the box centre, width and height as fractions of the frame). YOLO26 predicts end to end, so Ultralytics 8.4.46 applies no non-maximum suppression (it keeps the boxes above `--conf`, at most 300); `merge_detections` then suppresses boxes at IoU 0.5 regardless of class. The dumps of the follow-up checks used `--conf 0.05` and were filtered at 0.25 before tracking. The weights are not redistributed (see below).

## Rebuilding the results

    bash journal2026_pa/setup_workspace.sh /tmp/ws      # about 2 GB once extracted
    python3 journal2026_pa/smoke_test.py /tmp/ws         # Python 3.10+, SciPy, NumPy; no GPU, imagery or weights

The smoke test reruns every analysis script on the archived outputs, compares each rewritten result with its
frozen copy, runs `journal_numbers.py --check`, and finally checks every number printed in the article against
the frozen results (`claims_pa_1121.py`); `external_summary_1122.py --only apple` rebuilds the APPLE MOTS parts of
`external_checks_1122.json`; `vine_calibration_1122.py` recomputes every stored calibration of the independent detectors from their per-fold counts and adds the same calibration on the cross-validated counts. Values that a frozen file rounds to three decimals are checked on
the unrounded value (`supplementary_checks_1121.py`), with half-up rounding as printed. `identity_metrics.json`
(TrackEval on the GrapeMOTS annotation files) is not rebuilt here.

## Not redistributed

GrapeMOTS imagery and annotations, apart from the four frames shown in `figures/Fig1.jpg` (CC BY 4.0, Ariza-Sentís et al., *Data in Brief* 54 (2024) 110432,
https://doi.org/10.5281/zenodo.10625595; the per-frame outputs carry the reference identities derived from
its masks), the detector weights (available from the corresponding author on request) and the per-frame
detection dumps of the main grid used for replay (the dumps of the independent detectors are in `vine_calibration_1122`, those of the YOLO26m detectors and of the batch-8 retrain in `pa_followup_1124`). APPLE MOTS imagery (CC BY 4.0, de Jong et al., *IEEE RA-L* 7 (2022);
https://doi.org/10.5281/zenodo.5939726) is not included; the archived outputs carry the reference boxes derived
from its masks, with attribution. LettuceMOTS (Hu et al., *Journal of Field Robotics* 41 (2024) 570-586;
https://github.com/NanH5837/LettuceMOTS) states no data licence, so only its counts are archived
(`external_checks_1122.json`, and in `pa_followup_1124` the count summaries of the check with a real detector, without its per-frame outputs or detections); `runner/build_lettuce_shim_1122.py` and `runner/oracle_external_1122.py`
rebuild its per-frame outputs from the public download. The four AgriSORT grape sequences (Saraceni et al., ICRA 2024;
https://github.com/Lio320/AgriSORT) carry no licence either; only their counts are archived, and
`runner/queue_lazio_oracle_1122.py` downloads them and reruns the five associators.
