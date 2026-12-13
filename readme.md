# Caracal RG 

This repository contains code for the CARACAL audio processing project, which is a collaboration between WildCRU at the University of Oxford and Earth Sensors Ltd.  

# File structure 

src/



## Preparing embeddings by partition

On the embeddings page, select **Create embeddings for** and click
**Prepare recordings**. Choose Main, one named partition, Training data
(Main and all Train partitions), Test data (all Test partitions), or All data.
Only missing chunks in the selection are computed. Shared chunks use the
same database entry. Coverage and remaining audio refer to the whole project.
The selection applies to this preparation run independently of classifier settings.

## Importing ground truth

Before creating classifiers, open **Partitions → Import ground truth** and select a folder.
Use one UTF-8 text file per labelled WAV. For example, pair
`AB05/file_1718416800.wav` with `AB05/file_1718416800.txt`. If different recorders
reuse filenames, keep their recorder folder names in the label folder.

Each non-empty line has three tab-separated fields with no header. Give start
and end in seconds from the beginning of that WAV, followed by the species.

```text
0.663614	76.280658	Lion_1
80.000000	82.500000	LIon_2
```

The importer removes a trailing underscore and event number. It preserves
capitalisation, so this example creates separate **Lion** and **LIon** Test
partitions. Use the exact species name for the corresponding classifier.
Times must satisfy `0 <= start < end <= WAV duration`. The importer adds the
duration of preceding WAVs in the recording. Any positive overlap marks a
pipeline chunk present. An event ending at a chunk boundary does not label
the following chunk.

Only positive chunks are imported. Unmarked audio is not treated as absent.
To combine spelling variants, select the source (for example, `LIon`), click
**Merge partition**, and choose the destination (`Lion`). The destination name
is used for scoring. Shared chunks count once and original events are retained.
Partitions assigned to fixed reference metrics cannot
be combined.

Main and manual Train partitions supply eligible training audio. Test audio
is excluded from learning, including chunks shared by multiple Test species.

## Choosing data for training and detection

Select a classifier and open **Training data** before its first learning round.
Main and all Train partitions start checked. Keep at least one checked and
include any partitions containing existing training labels.

In **Learning progress → Test**, select any Test partition with labelled
positives. A manual partition with several targets lists each target separately.
Set **Settings → Classifier settings → Model training → Recall threshold**
(default 0.50). Train and Find score the known positives in each set once per run.
The table preserves each run's threshold. Review does not rescore.
The table counts detections (+) and misses (−). Recall is detections divided
by all known positives. Unlabelled and known absent chunks do not contribute.
Find uses the current fitted model without retraining. Random review before a model is available produces no score.

A dash means the full set could not be scored or the run predates these
measurements. Click Train to record new scores.

To compare an imported positive-only set, start a new scan of that named
partition with the same saved model and cutoff. Divide detected by scored
in the saved scan title. The results table omits chunks below the cutoff.
A named Test scan uses the original partition references, so a second
recording ID for the same audio does not add extra rows.
Changing the positive chunks starts a new series. Use a separate untouched
set for a final assessment if you use these curves to choose when to stop.

Under **Run detections on**, choose All data, Training data, Test data, Main
or one named partition. Training data means Main plus every Train partition,
regardless of the classifier's training choices. Each scan uses existing cached
embeddings and records the selection in the saved scan and CSV export.
