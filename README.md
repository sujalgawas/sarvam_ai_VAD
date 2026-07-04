# Learning Notes

I saw a random Reddit post online regarding Sarvam AI hiring interns by giving them an assignment to create a VAD from scratch. I didn't even know what VAD is. I only knew basic torchaudio stuff like how to load audio files, what a waveform is, sample rate, mel_transform, etc. Very basic things because I tried to create a music generator before (gave up because it was too complex for me at the time).

---

# Training Dataset

I took as many datasets as I could have taken. But I feel like one mistake that I did was I didn't diversify enough. Kaggle had a limitation of 30 GB RAM, so I had limited space anyway.

To fix the data, rather than just loading data until I filled up my RAM, I should have tried to take a more methodological approach and fix the imbalanced data.

It worked with my 7HZ Salnotes Zero mic, but gave horrible output with my laptop's mic. Basically, it could not pick speech from a bad mic because it had lots of disturbance which overshadowed everything.

I basically had no dataset which had bad quality audio. I mostly used Google's datasets and they obviously have high quality audio.

---

# Model

Rather than just reading these papers:

- https://ieeexplore.ieee.org/document/6637694
- https://ieeexplore.ieee.org/document/7780459

Maybe reading a bit more about how I should do classification would have helped, because from the above research papers I learned to use ResBlocks and LSTMs (I switched to GRU because it gave better results).

---

# Execution

I implemented my first intuition of chunking the audio and then predicting each chunk via the model.

I am sure there is a better way of doing this because this approach is slower.

The initial version was **0.5 seconds** for a **10 second audio**, and after optimization it became **0.137 seconds**, which is still very high for real-time usage.

WebRTC VAD does the same process in around **0.01 seconds**, which is about **13x better** than mine and also more accurate.

---

# Overall Thoughts

All together, I feel like I knew nothing about the audio side of things when I started working on this.

So a **3 hour** time limit for this execution was not possible for me.

Also, the deep learning approach itself is not really possible in that time because the model itself took **more than 6 hours** to train.

I'm not sure how a senior engineer would try to solve this problem in **3 hours**.