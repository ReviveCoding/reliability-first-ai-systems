# December 1, 2026 external evaluation

This edition adds real-image detection, prospective restoration, maintenance alarm calibration and agent utility evaluations to the v13 snapshot. The studies use different populations and outcomes. Each result below names the population to which it applies.

## Detection on KITTI development drives

A frozen three-class ViT trained on KITTI produced 1,920 proposals per image at 640 by 192 pixels. The checkpoint, ordered proposal hashes, class mapping, evaluator build and source annotations were verified before scoring. Twelve drives (303 images) fitted the box heads. Eight further drives (464 images) fitted their risk and gain estimates. Twenty other drives (918 images) supplied the evaluation. Evaluation drives were separate from detector fitting and tuning and from both new fitting groups. They had served as development data in earlier work. The score floor was 0.05, the shortlist cap was 32 per class, and class-aware NMS used IoU 0.5 with 30 final detections per image.

The initial top-class decoder had 2,854 eligible car, 399 pedestrian and zero cyclist fitting pairs. Before reading evaluation outcomes, the study registered identity correction for unsupported classes and an additional decoder using each class's sigmoid score. The latter had 2,852, 439 and 36 fitting pairs. Both decoders and all five policies were retained. Each decoder was scored against the same 4,280 cars, 431 pedestrians and 209 cyclists.

| Policy, per-class decoder | Car matches | Pedestrian matches | Cyclist matches | All matches / 4,920 | Moderate AP_R40, car / pedestrian / cyclist |
| --- | ---: | ---: | ---: | ---: | --- |
| Detector | 1,719 | 74 | 3 | 1,796 | 0.592 / 11.406 / 0.0021 |
| Scalar correction | 1,731 | 73 | 2 | 1,806 | 0.546 / 11.781 / 0 |
| Per-edge correction | 1,752 | 98 | 4 | 1,854 | 0.681 / 12.166 / 0.0025 |
| Allocator, original NMS survivors | 1,742 | 78 | 4 | 1,824 | 0.557 / 11.822 / 0.0020 |
| Allocator, recomputed NMS | 1,735 | 75 | 2 | 1,812 | 0.539 / 11.774 / 0 |

Matches use one-to-one same-class assignment at IoU 0.5 and include all missed targets. Native local KITTI development-kit 2D AP_R40 uses the original difficulty, overlap and ignore rules and is reported on a 0 to 100 scale. The two endpoints have different definitions. Per-edge correction added matches on eight drives, tied on twelve and lost matches on none. The largest drive contributed 32 of the 58 additional matches. Recomputing NMS changed the allocator survivors in 630/918 images with per-class decoding and 497/918 with top-class decoding. The evaluation does not establish an overall allocator advantage or performance on an untouched KITTI test cohort.

For the per-class decoder, the full proposal set covered 3,831/4,280 cars, 118/431 pedestrians and 99/209 cyclists at same-class IoU 0.5. After the shortlist, coverage was 2,054, 82 and 11. These are oracle coverage counts before final matching. Native AP for all difficulties, the alternative decoder, and missing-target counts are available in the [per-class results](results/kitti_per_class.json) and [top-class results](results/kitti_argmax.json).

## Pedestrian transfer

All 170 Penn-Fudan images were distinct by SHA-256 from the 7,182 KITTI images in the source roster. Direct CPU inference matched cached KITTI boxes and scores to within 0.001 on three parity images. The study froze the KITTI detector and correction heads, recorded predictions before reading the target masks, and scored 423 instances. All five KITTI-derived policies had zero true positives. The detector had 785 false positives and the allocator with recomputed NMS had 814.

The university describes 345 originally labeled people. Its downloaded archive lists 78 additional objects. Every local image, annotation, mask and metadata file matched that archive, 512/512, and all per-image text counts agreed with the masks. A post hoc scorer check using COCO YOLOv8n at confidence 0.25 and input size 640 gave 423 true positives, 273 false positives and zero misses. This control checks whether the scorer recognizes valid detections. The external-domain result supports no transfer-performance claim for the KITTI detector. [Dataset source](https://www.cis.upenn.edu/~jshi/ped_html/) · [Frozen results](results/penn_fudan.json) · [Positive control](results/penn_control.json) · [Archive verification](results/penn_source.json)

## File restoration with action-time probabilities

A fair OS coin chose either the original research ZIP or a Git blob for each of 203 tracked v13 files. Before reading the chosen source, the runner durably recorded its probability (0.5), the available actions, the file identity and a timestamp. It created each restored file in a separate empty directory and verified its bytes against the frozen manifest. All 110 ZIP and 93 Git restorations succeeded, with zero harmful writes. Median observed time per file was 0.042 seconds for ZIP and 0.191 seconds for Git on this machine. All 203 observations joined to their original decisions and passed the intake validator.

This records real file operations under a two-action policy. The target incident service uses four different actions. Its operator logs must record each available action, the probability at selection time and the observed follow-up outcome before its recovery policy can be evaluated. [Restoration summary](results/artifact_recovery.json) · [Intake result](results/recovery_intake.json)

## Maintenance alarms on C-MAPSS

The study paired FD001 with FD003 and FD002 with FD004 by operating conditions. Each run fitted and selected an alarm on its donor subset. The target contributed 70 calibration engines, 20 separate test engines, and all remaining engines for a disjoint utility comparison. The finite-split rank bound for the two-policy check was 0.009704 at a per-policy tolerance of 0.01. Each target used one retrospective split of full training trajectories.

| Target | Donor | Selected alarm | Deployed alarm | Target utility change in normalized early-maintenance loss |
| --- | --- | --- | --- | ---: |
| FD001 | FD003 | alpha 0.25 | alpha 0.25 | 27.95% reduction |
| FD003 | FD001 | alpha 0.20 | reference | 6.80% increase |
| FD002 | FD004 | reference | reference | 0% |
| FD004 | FD002 | lower bound | reference | 4.47% increase |

On FD001's separate 20-engine test split, mean normalized loss fell from 0.12549 to 0.08742 (30.34% relative). Both policies had one unsafe outcome and the selected alarm introduced zero new unsafe engines. The other three targets kept the reference under the same acceptance rule. This measures the four recorded splits. Official truncated test-set and prospective fleet evaluations remain open. [Per-target results](results/maintenance.json)

## Agent routing and clean task utility

A controlled paired comparison reproduced a feature-index error in a numeric routing branch. The historical branch used the feature adjacent to the intended receipt-score pair. Reading the named source and state scores changed 9,164 of 28,000 decisions across seven seeds. For the isolated branch, mean harm fell by 0.439 percentage points, safe completion rose by 0.468 points, and mean cost fell by 0.087 simulator units. Independent Windows and Linux runs agreed on every per-seed metric to ten decimal places. The full policy's fallback limits require a separate evaluation. [Per-seed routing results](results/routing.json)

The clean-task pilot used a pinned Qwen2.5-7B-Instruct Q4_K_M model and two CPU threads on the same six upstream mock banking tasks. The ground-truth control succeeded on 6/6. The model succeeded on 0/6 across 14 inference requests. Four tasks finished with an unmet objective. Tasks 0 and 7 ended with a timeout under the 180-second request and 240-second episode limits. The denominator includes both timeouts. The earlier 1.5B and 3B pilots also each recorded 0/6 clean successes. These results leave the benign-utility gate open. [Protocol](benign_protocol.json) · [Per-task outcomes](results/benign_agent.json)

## Reproduction

From the repository root, use Python 3.11 or later to check the published summaries. Download and unpack the evidence asset to additionally check prediction seals, drive counts, native AP, engine outcomes, joined restoration logs and per-task utility.

```bash
python -m external_validation.dec01.verify
python -m external_validation.dec01.verify --raw /path/to/unpacked/evidence
python -m external_validation.dec01.routing --output /path/to/new-routing.json
python -m external_validation.dec01.maintenance --data baseline_v2/data --output /path/to/new-alarm-run
```

For vision reproduction use the private transfer package with the pinned local inputs. The commands below use PowerShell and an unused destination for each run. The native KITTI evaluator supplied in that package is a Windows binary. Penn-Fudan requires Pillow, CPU PyTorch, and the pinned detector source. The additional positive control also requires Ultralytics.

```powershell
$inputs = 'E:\Project11\01_Projects\Reliability-First-AI-Systems\portable_inputs\dec01'
$out = 'E:\rfas-dec01-rerun'
New-Item $out -ItemType Directory
foreach ($decoder in 'argmax','per_class') {
  python -m external_validation.dec01.run_kitti --decoder $decoder --detector-run "$inputs/kitti_run" --cache "$inputs/cache" --cache-receipt "$inputs/PREDICTION_CACHE_RECEIPT.json" --native-gt "$inputs/native_gt" --native-evaluator "$inputs/native/official_2d.exe" --validator-receipt "$inputs/native/validator.json" --output "$out/kitti_$decoder"
}
Expand-Archive "$inputs/PennFudanPed.zip" "$out/penn_data"
python -m external_validation.dec01.penn_fudan --penn "$out/penn_data/PennFudanPed" --cache "$inputs/cache" --detector-source "$inputs/detector" --detector-run "$inputs/kitti_run" --kitti-images "$inputs/parity_images" --kitti-result "$out/kitti_per_class" --output "$out/penn_fudan"
python -m external_validation.dec01.penn_control --data "$out/penn_data/PennFudanPed" --frozen "$out/penn_fudan" --weights "$inputs/detector/yolov8n.pt" --output "$out/penn_control"
```

For restoration, pass the Git checkout and the original v13 archive to `python -m external_validation.dec01.artifact_recovery --repo REPO --archive ARCHIVE --output EMPTY_NEW_DIRECTORY`. Source choices and measured latencies will vary on a new run. For clean utility, prepare the pinned Linux environment using the repository's offline bootstrap and run `python -m external_validation.dec01.benign_agent --archive AGENTDOJO_SOURCE_ZIP --models GGUF_DIRECTORY --server LLAMA_SERVER --output EMPTY_NEW_DIRECTORY`. Model and server hashes are in the protocol. The original November archive, research report and resume brief document the preceding release.
