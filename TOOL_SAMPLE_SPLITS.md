# Unseen-tool and unseen-capture evaluation

Use `--split-by tool-sample` to export `train`, `validation`, `test_known`, and
`test_unseen`. Set `--test-size 0` to use only validation and unseen-tool testing.

```bash
conda activate flowsis-data
cd /home/pricyspark/flowsis-data
python build_dataset.py \
  --output-path exports/combined-tool-sample-coarse-v3 \
  --label-fields tool_class \
  --split-by tool-sample --unseen-tool-size 0.1 \
  --capture-grouping sample \
  --validation-size 0.1 --test-size 0.1 \
  --video-sections 0 --seed 42
```

Install/update the environment's `scikit-learn` dependency before using this mode.
No new dependency is imported for legacy split modes. Class labels are taken
verbatim from source metadata: fix inconsistent spellings there before export.

## Rules

- Select approximately 10% of physical Tool IDs (rounded up) as unseen. Seeded
  selection checks feasibility against class and physical-tool training coverage.
  It is constrained selection, not an unconstrained random sample. Rare/singleton
  classes may therefore be absent from unseen-tool testing; inspect class counts.
  Use `--unseen-tool-ids ID1 ID2 ...` for a predefined identity holdout instead.
- Withhold entire connected capture groups containing selected tools, including
  frames where only a known companion appears. Groups connect shared Sample IDs
  and Video IDs, including all converted clips of the same original recording;
  `--capture-grouping session` also connects capture sessions.
- Reserve training groups covering all remaining physical tools and supervised
  labels. Use scikit-learn GroupShuffleSplit to allocate the other groups to
  validation and known-tool testing. Selection never uses model scores.
- Video, multi-tool and background coverage is required in each known-tool split
  when enough free groups exist; otherwise the report records a warning. Among
  1,024 seeded GroupShuffleSplit candidates, selection prioritizes training video
  class coverage, then supervised class coverage in validation and known-tool
  testing, then video class coverage in those splits, and finally row-count
  deviation. Whole-capture swaps can improve the same criteria while preserving
  known-tool and training-class coverage. Selection uses metadata alone. A failed
  feasible draw search raises an actionable error.
- Validation/test-size fractions refer to the remaining capture-group count,
  rounded up, after novel-tool quarantine. They do not refer to image counts.
  Their nominal training remainder is 80% in the example. Unequal group sizes,
  quarantine and mandatory coverage prevent an exact overall frame percentage.
- `test_known` tools must have visible, mask/class-valid base training examples.
  Merely listing a Tool ID in an empty/occluded training frame is insufficient.
- `test_unseen` is an unseen-tool **scene cohort** and may contain known companions.
  The report lists selected unseen IDs and known companions separately. Filter
  target metrics to the selected IDs when claiming unseen-tool performance;
  existing evaluators score all annotations by default. Report whole-scene results
  separately. No automatic target-filtered metrics are added by this splitter.
- Impossible requests fail with a coverage explanation; tools are not silently
  leaked into training to meet fractions. Add captures or lower requested sizes.
- Original recordings remain whole; combining this mode with section splitting
  is rejected. Every eligible contiguous accepted run is retained as an
  independent temporal sequence within the recording's assigned split.

`build_report.json` records tools/group counts and class coverage.
`split_assignments.json` records image/frame-to-split assignments and held-out IDs
for the export. Keep both for experiment reproducibility. Future builds compute
new assignments against the current eligible data and split parameters.

Training uses the normal `train` and `validation` names. For evaluation choose
`--split test_unseen`, or `--split test_known` when a known-tool test split was
requested. The splits are evaluated separately. Do not use either test cohort
for checkpoint selection. Existing models trained on held-out identities
cannot be described as unseen-tool models; use compatible clean initialization.
This is within-category physical-instance generalization, not novel-class learning.

The standard primitive is documented at:
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html
An example of physical-instance holdouts for category recognition is:
https://rgbd-dataset.cs.washington.edu/dataset.html
