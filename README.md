# Short Video Virality Prediction
Predict the amount of views that a short video piece will achieve on YouTube Shorts, based on the video transcript.

## Methodology
A dataset of transcripts is embedded via different text embedding models. They are chosen based on the MTEB Leaderboard pareto for a model small enough to run on a small home pc. At the time of creating this repo, this is `microsoft/harrier-oss-v1-0.6b`.

The prediction target is chosen as log(views + 1).
That way we can easily group the videos in different hype levels. E.g. 100 views is way less viral than 1,000, but 1,000,000 is still as viral as 1,000,100.

We measure the progress in training by how well predicted views correlate with the actual views using spearman correlation.

To allow the model to generalize on unseen channels and prevent recognizing a good-running or bad-running channel by keywords in the transcript, the split was strictly with channels either in the train or test split.

## Data
### Source
As datasource I used publicly available transcriptions from YouTube shorts. I used only videos between 7 and 540 days age. Please see the next Section Dealing with different video ages for how I dealt with the time-dependent views change.

### Format
SQLite database `data/shorts.sqlite` (not included in this repo).
One table `shorts`, one row per video:

| Column            | Type    | Description                                              |
|-------------------|---------|----------------------------------------------------------|
| `video_id`        | TEXT    | YouTube video ID (primary key)                           |
| `channel_id`      | TEXT    | YouTube channel ID, used to split train/test by channel  |
| `published_at`    | TEXT    | Upload time (ISO 8601, UTC)                              |
| `last_visit_date` | TEXT    | Time the view count was last fetched (ISO 8601, UTC)     |
| `views`           | INTEGER | View count at `last_visit_date`                          |
| `transcript`      | TEXT    | English transcript of the spoken audio                   |

Pre-filtered: English transcripts only, more than 50 characters, vertical videos only (height > width).
Target: `y = log10(1 + views)`, only for videos aged 7–540 days at `last_visit_date`.

### Dealing with different video ages
The transcripts are from different YouTube shorts and these shorts are of different age. I needed to find a metric that works reliably while also allowing me to get a big amount of data with reasonable effort.
To do this, I plotted the median views of the short form videos over time. A clear pattern evolved: Views seem to correlate with time for only the first seven days.
Intuitively this makes sense: A bad video gets a few views during the first days, then it is not suggested to new users anymore.
A good video on the other hand will be pushed more, but will reach most of the viable target audience within seven days. Afterwards it will still get pushed to some users, but most of the time not in an amount that is relevant to our log(views + 1) labels. E.g. a video with 1M views after 7 days will most often not suddenly be pushed to 10M views later on, though a few 10s or 100s of thousands of additional views might still accumulate.

## Validation
### Comparison with decision models
To ensure the predictive value of the model is actually better than a very easy baseline, I compared to prompting a common decision model (`typesafe/jev-1.13`) to estimate if a short transcript will go viral, defined as more than 1M views.
Prediction results from `jev-1.13` had a spearman correlation with the actual view counts of 0.089 with an error between -0.05 and 0.23, so the confidence interval crossed zero. It was tested on only 212 videos, only one per channel.

## Results
### Ridge
A ridge model yielded solid results. An MLP did not improve over Ridge. I trained on only 3,000 different channels, the spearman rho is still rising with more data.
The best model achieved a correlation of 0.684 with the actual views with an error in the range of +/- 0.021, tested over 5 different random splits.

![Learning curve: Spearman vs. number of training channels](learning_curve_harrier_0.6b.png)

When put in prediction buckets of <100,100-1k,1k-10k,10k-100k,100k-1M,1M-10M,>10M, ~29% of unseen shorts from unseen channels are sorted into the correct bucket and ~75% are sorted in the correct or a neighbouring bucket.


### LoRA
I figured some information might be lost in the pretrained harrier model already. To make an easy example,it might be good for a video transcript to fulfill a promise/satisfy an expectation that was made in the videos beginning. The harrier embedding model is only trained to have full sentences with similar meaning output a simlilar vector. 
I replaced the models head with a linear layer that will output the predicted amount of log(views) and used LoRA to fine tune the model on that task.
It trained over two epochs with the same data as the Ridge, but achieved a spearman correlation of 0.748.
It sorts ~40% of the short transcripts into the correct prediction bucket and ~83% into the correct or neighbouring bucket.

![Confusion matrix of predicted vs. actual view buckets for LoRA fine-tuned harrier model](confusion_buckets.png)


## How to run
1) Collect data in the format specified in the data section.
2) run `pip install -r requirements.txt`
3) run `python embed.py`. (Downloads the embedding model specified in config.py, microsoft/harrier-oss-v1-0.6b by default)
4) run `python train_ridge.py`
5) run `python predict.py transscript.txt` or `echo "YOUR TRANSCRIPT" | python predict.py`# short-virality-estimator
