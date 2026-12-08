# Tool ID audit — November 6, 2026

**Tool folder 14 is contaminated and should not be used to identify videos.**
Its stainless-scissor captures overlap tool 17 exactly, while its newer
gold-handled captures visually show scissors. Neither set establishes the
gold-handled needle holder that the physical label identifies as tool 14.

The audit checked all 1,477 raw images, 1,497 converted images, 1,387 image
manifest rows, and 1,411 object rows for file coverage, exact duplicates, and
manifest consistency. Visual review covered representative captures across
every numbered folder, every converted capture in folders 12, 13, and 14, and
additional tool-11 comparisons. This is not a physical-label verification or
an exhaustive visual review of every capture in the remaining folders.

## Confirmed conflict: tool 14 versus tool 17

| Evidence | Finding |
| --- | --- |
| Exact SHA-256 comparison | 55 raw captures under `raw-images/14/` are byte-for-byte copies of captures under `raw-images/17/`. Their 55 converted JPG pairs are also byte-for-byte identical. |
| Object labels | Those same captures are labeled `needleholder / unnamed`, confidence `0`, under 14, versus `scissors / mayo`, confidence `1`, under 17. |
| Current tool-14 coverage | There are **58 tool-14 object rows**, all referring to `IMG_2565`–`IMG_2680` captures. None has a mask. Tool 14 is present in the current local object manifest, although it was absent from the last pre-DVC Git version. |
| Three additional captures | `images/14/IMG_2673.jpg`, `IMG_2674.jpg`, and `IMG_2675.jpg` have no counterparts in folder 17. They visually show the same stainless scissors and fall inside the same September 3 capture sequence. Treat them as likely missing members of the tool-17 sequence, pending identity confirmation. |
| New gold-handled captures | Folder 14 also has **31 converted gold-handled scissor images**, from raw batches `IMG_0362`–`IMG_0377` and `IMG_0476`–`IMG_0492`. None is registered in either manifest. The raw batches have 32 files; `IMG_0370` fails marker detection. |

See the [visual comparison](data/audits/tool-ids-2026-11-06/compare.jpg),
[first tool-14 contact sheet](data/audits/tool-ids-2026-11-06/tool-14-1.jpg), and
[second tool-14 contact sheet](data/audits/tool-ids-2026-11-06/tool-14-2.jpg).
The [duplicate-pair CSV](data/audits/tool-ids-2026-11-06/conflicting_capture_pairs.csv)
lists every exact pair and its SHA-256, separately for raw and converted media.
No other exact duplicate groups were found among the raw images or among the
converted images.

### What the history establishes

1. The September 3 commit `cca6e24` already records the stainless-scissor
   sequence as tool **17**, class `scissors`, name `mayo`.
2. October 29 commits `8063e12` and `0207b53` upload the two gold-handled
   batches directly into **raw folder 14**. Thus, the gold captures' folder
   assignment predates their conversion. Their EXIF dates are August 25,
   from an iPhone 15 Pro; the stainless-scissor sequence is dated September 3,
   from an iPhone 14 Pro Max.
3. The last Git tree before the October 30 DVC migration contains 32 raw
   gold captures under 14, no converted `images/14/` folder, no tool-14 object
   rows, and 55 raw/converted captures under 17.
4. The locally cached DVC snapshot committed as `cbed824` on November 5
   already contains 90 raw files and 89 JPGs under 14, along with the 58
   `needleholder / unnamed / 0` object rows. The later snapshot `bf92497`
   retains this conflict. The duplication therefore appears between the last
   pre-DVC Git tree and the November 5 snapshot; it predates the video
   converter changes.

These records narrow the interval but do not establish who copied or
relabeled the files. The initial October 30 DVC snapshot is not cached locally,
so that snapshot's contents were not inspected. Snapshot evidence is saved in
[history.json](data/audits/tool-ids-2026-11-06/history.json).

### Where the expected needle holder might be

Folder **13** contains a gold-handled needle-holder candidate, including
`IMG_0443.jpg` and the open-jaw views around `IMG_0465`–`IMG_0481`. All 31
converted images there are unregistered. Its captures are dated August 31,
from an iPhone 15 Pro. See its
[contact sheet](data/audits/tool-ids-2026-11-06/tool-13-1.jpg).

Folder **7** also contains a gold-handled needle-holder candidate, already
registered as `needleholder / tungstencarbidejaws`, confidence `0.7`.
Compare `images/7/IMG_2541.jpg`. The photos alone do not establish whether
either candidate carries physical label 14. They are candidates for checking,
not an established 13↔14 or 7↔14 swap. Gold handles alone cannot establish
physical identity.

The overlapping filenames in folders 13 and 14, such as `IMG_0476`, are
**different photographs**, not duplicate files. Their EXIF dates differ.

## Other completeness and consistency findings

| Finding | Count / affected folders | Interpretation |
| --- | --- | --- |
| Converted images absent from both manifests | **110**: 12 → 32; 13 → 31; 14 → 31; `multi/` → 16 | Tools 12 and 13 have no object metadata at all. Their physical identities must be established before registering videos against them. Multi-tool images require explicit declarations. |
| Converted images without local originals | **32**, all under tool 33 | These are the `IMG_1031`–`IMG_1067` captures listed individually in the evidence CSV. Their existing JPGs and annotations are available, but conversion cannot recreate them from the local raw dataset. |
| Raw images without converted JPGs | **12**: 13 → 1; 14 → 1; 30 → 10 | Re-running the current marker detector in memory confirmed that **all 12 fail detection**. These omissions are consistent with the converter's rejection policy; they are not evidence of reassigned IDs. |
| Registered images without a Sample ID | **179** | Includes all 36 tool-4, 54 tool-15, and 55 tool-17 images, plus smaller incomplete groups elsewhere. These are grouping warnings, not proof of an identity error. |
| Broken references or manifest schema errors | **0** from the existing structural verifier | No duplicate Image IDs/instance keys, missing registered image files, stale object Filepath/Sample ID copies, stale Tool IDs summaries, or numeric-folder/object-ID mismatches. All labels are internally consistent within each Tool ID; that consistency does not prove the physical identity is correct. |

Exact paths and counts are saved in:

- [Folder summary](data/audits/tool-ids-2026-11-06/folder_summary.csv)
- [Undocumented images](data/audits/tool-ids-2026-11-06/undocumented_image.csv)
- [Missing originals](data/audits/tool-ids-2026-11-06/missing_originals.csv)
- [Missing crops and current detection errors](data/audits/tool-ids-2026-11-06/missing_crops.csv)
- [Ungrouped images](data/audits/tool-ids-2026-11-06/ungrouped_image.csv)
- [Full structural verifier findings](data/audits/tool-ids-2026-11-06/manifest-issues.json)

The representative visual review did not establish another mixed physical-ID
folder beyond 14. Several instruments legitimately share subtype labels;
matching class/name strings are not grounds to merge their physical IDs.
Tool 11's existing review log questions its `lineman` subtype, but that is
a taxonomy question, not evidence of a folder-ID swap; its surgical context
also matters. A [tool-11 comparison](data/audits/tool-ids-2026-11-06/tool-11.jpg)
is available for review.

## Recommended reconciliation

Confirm the physically labeled needle holder against folders 7 and 13 first.
Record the confirmed mapping before assigning videos to tool 14. Preserve the
verified tool-17 images and masks while separating its duplicate copies from
folder 14. Review the three tool-14-only stainless captures as potential tool-17
recoveries. The gold-handled scissors need their own confirmed physical ID;
the photos do not justify inventing one. Register folders 12 and 13 only after
their identities are confirmed, and restore tool 33's missing originals if
available.

Accepting `prepare_manifests.py`'s prompt to add the 31 undocumented tool-14
JPGs would reuse its existing `needleholder / unnamed / 0` metadata for the
gold-handled scissors. Reconcile that folder before accepting its intake prompt.

Identity labels, media paths, masks, sample IDs, and angles were preserved
during this audit. Only the requested object-row ordering changed in the
dataset: all **1,411 rows are sorted numerically by Tool ID**, with every row
value preserved. A pre-sort copy and the comparison hashes are in the audit
directory. The shared writer in `annotations.py`, used by
`prepare_manifests.py` and annotation commands, now maintains numeric Tool ID
grouping, retaining image order within each tool. The image manifest keeps
its existing completion-first ordering. Validation: **301 tests passed**.

The manifest and evidence files under `data/` are DVC-managed; Git tracks this
report and the code changes. The DVC pointer was not refreshed or published.
