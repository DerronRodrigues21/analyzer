# Conversation Analysis Summary

## Overview

| Metric | Value |
| --- | --- |
| Date range | `2026-01-05` → `2026-04-28` (114 days) |
| Active days | 60 |
| Total messages | 375 (6.25 / active day) |
| Text messages | 352 |
| Merged turns | 313 |
| Sessions | 60 |

## Speaker Metrics

| Speaker | Messages | Share | Turns | Avg Words | Avg Burst | Emoji/100 | Reactions Rx | Mean Sentiment | Initiations | Median Reply (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alex | 187 | 49.9% | 151 | 7.8 | 1.13 | 11.7 | 18 | 0.395 | 48.3% (29) | 2.0 |
| Sam | 188 | 50.1% | 162 | 8.0 | 1.12 | 13.8 | 13 | 0.408 | 51.7% (31) | 2.0 |

## Emotional Mirroring

Session-level sentiment correlation between **Sam** and **Alex**: `r = 0.464` (`p = 0.0002`, `n = 60` paired sessions).

## Model Comparison (VADER vs. Twitter-RoBERTa)

- **Turns evaluated:** 313
- **Label agreement:** 68.1%
- **Polarity correlation:** `r = 0.648`
- **Disagreements:** 100 (9 containing emojis)

## Top Non-Neutral Emotions (GoEmotions)

| Emotion | Mean Probability |
| --- | ---: |
| Approval | 0.1409 |
| Admiration | 0.1236 |
| Curiosity | 0.0652 |
| Amusement | 0.0606 |
| Joy | 0.0535 |
| Excitement | 0.0425 |
| Gratitude | 0.0399 |
| Annoyance | 0.0309 |
| Love | 0.0270 |
| Confusion | 0.0257 |

## Charts

### 01 Sentiment Timeline

![01 Sentiment Timeline](01_sentiment_timeline.png)

### 02 Emotion Breakdown

![02 Emotion Breakdown](02_emotion_breakdown.png)

### 03 Activity Heatmap

![03 Activity Heatmap](03_activity_heatmap.png)

### 04 Conversational Dynamics

![04 Conversational Dynamics](04_conversational_dynamics.png)

### 05 Model Comparison

![05 Model Comparison](05_model_comparison.png)
