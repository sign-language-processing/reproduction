#!/usr/bin/env bash
# Data preparation for Table 2 with the authors' scripts at the pinned commit, in the order and with the
# arguments of their generateDataset-*-chame.sh and 3.Classification/ChaLearn-2021-LAP/2-generateDataset-*-chame.sh.
# Run from the repository root; expects Data/AEC/{Videos/RawVideo,SRT/SRT_SIGN},
# Data/PUCP_PSL_DGI156/{Videos/original,SRT/SRT_SEGMENTED_SIGN} and Data/list5.csv in place.
set -euxo pipefail
# Resumable: each step leaves a marker in .prep_steps/ and is skipped on a re-run.
mkdir -p .prep_steps
step() { local name=$1; shift; [ -f ".prep_steps/$name" ] && return 0; "$@"; touch ".prep_steps/$name"; }

for d in 2.Segmentation 4.Translation/FrameToKeypoint 5.Preparation; do cp -r utils "$d"; done
CL=3.Classification/ChaLearn-2021-LAP
# The authors' createFolder() uses os.mkdir; their checkout already had Data/*/Dataset (committed readyToRun files).
mkdir -p Data/AEC/Dataset Data/PUCP_PSL_DGI156/Dataset
for s in train val test; do mkdir -p "$CL/project/data/mp4/$s" "$CL/project/data/kp/$s" "$CL/project/data/kpflow2/$s"; done

# 1. Segment signs from the SRTs (AEC: fixed interpreter square, as in the commented call of generateDataset-AEC-chame.sh)
step seg-aec python 2.Segmentation/segmentPerSRT.py --rawVideoPath Data/AEC/Videos/RawVideo/ --srtPath Data/AEC/SRT/SRT_SIGN/ \
  --outputVideoPath Data/AEC/Videos/SEGMENTED_SIGN/ --flgGesture 1 --width 220 --height 220 --x1 380 --y1 988
step seg-pucp python 2.Segmentation/segmentPerSRT.py --rawVideoPath Data/PUCP_PSL_DGI156/Videos/original/ \
  --srtPath Data/PUCP_PSL_DGI156/SRT/SRT_SEGMENTED_SIGN/ --outputVideoPath Data/PUCP_PSL_DGI156/Videos/SEGMENTED_SIGN/ --flgGesture 1

# 2. MediaPipe Holistic keypoints, cropped clips and dict.json (MediaPipe 0.10.15 environment, see modal_app.py)
step kp-aec "$MP_PYTHON" 4.Translation/FrameToKeypoint/ConvertVideoToDict.py --inputPath Data/AEC/Videos/SEGMENTED_SIGN/ \
  --dict_output Data/AEC/Dataset/dict/ --keypoints_output Data/AEC/Dataset/keypoints/
step kp-pucp "$MP_PYTHON" 4.Translation/FrameToKeypoint/ConvertVideoToDict.py --inputPath Data/PUCP_PSL_DGI156/Videos/SEGMENTED_SIGN/ \
  --dict_output Data/PUCP_PSL_DGI156/Dataset/dict/ --keypoints_output Data/PUCP_PSL_DGI156/Dataset/keypoints/

# 3. Five-sign samples (seed-52 shuffle inside DictToSample.py)
step sample-aec python 5.Preparation/DictToSample.py --dict_Path Data/AEC/Dataset/dict/dict.json --shuffle \
  --output_Path Data/AEC/Dataset/readyToRun/ --words_File Data/list5.csv --words 5
step sample-pucp python 5.Preparation/DictToSample.py --dict_Path Data/PUCP_PSL_DGI156/Dataset/dict/dict.json --shuffle \
  --output_Path Data/PUCP_PSL_DGI156/Dataset/readyToRun/ --words_File Data/list5.csv --words 5

# 4. ChaLearn inputs: AEC train/val (80/20, random_state 42), PUCP-DGI test only (one step)
[ -f .prep_steps/chalearn ] && exit 0
cd "$CL/data"
python excel.py --dictPath ../../../Data/AEC/Dataset/dict/dict.json --keyPath ../../../Data/AEC/Dataset/readyToRun/
python stage2.py 1
python excel.py --dictPath ../../../Data/PUCP_PSL_DGI156/Dataset/dict/dict.json \
  --keyPath ../../../Data/PUCP_PSL_DGI156/Dataset/readyToRun/ --splitRate 1.0
python stage2.py 0
cd ..
cp data/train_val_labels_STAGE2.csv data/test_labels_STAGE2.csv project/
python obtain_videos.py --allfiles ../../Data/AEC/Videos/cropped/
python obtain_videos.py --train 0 --allfiles ../../Data/PUCP_PSL_DGI156/Videos/cropped/
python count_frames.py
python count_frames.py --train 0
python extract_keypoint.py --src ../../Data/AEC/Dataset/keypoints/ --keyPath ../../Data/AEC/Dataset/readyToRun/
python extract_keypoint.py --train 0 --src ../../Data/PUCP_PSL_DGI156/Dataset/keypoints/ \
  --keyPath ../../Data/PUCP_PSL_DGI156/Dataset/readyToRun/
python extract_poseflow.py
python extract_poseflow.py --train 0
cd ../..
touch .prep_steps/chalearn
