# State Space Models on Raw Audio

A diagonal state space layer (S4D) written in PyTorch, computed three ways: a naive loop, a parallel scan and FFT convolution. It classifies ten spoken keywords from raw 16 kHz audio, with no spectrograms.

![Time and memory of an SSM layer and self-attention](figures/ssm_vs_attention.png)

## Results

| Model | Parameters | Test accuracy |
|---|---|---|
| Time-invariant (S4D) | 59,466 | 92.1% |
| Selective | 59,466 | 84.2% |

Both used the same settings for six epochs. The selective model was still improving when training stopped, and each of its epochs took about 17 times longer.

| Computation of the same layer | Time | Peak memory |
|---|---|---|
| Naive loop | 2.213 s | not measured |
| Parallel scan | 0.110 s | 925 MB |
| FFT convolution | 0.010 s | 273 MB |

At length 16,000 one S4D layer took 0.011 s and 0.8 GB for a forward and backward pass. Self-attention with an explicit score matrix took 0.230 s and 16.7 GB.

![Learned step size on a spoken clip](figures/selective_step_size.png)

## Running it

```bash
pip install -r requirements.txt
jupyter lab s4d_raw_audio.ipynb
```

Extract Google Speech Commands into `data/speech_commands/`. The saved outputs come from my original run on an NVIDIA RTX 5000 Ada.

## References

- Gu et al. (2022), [On the Parameterization and Initialization of Diagonal State Space Models](https://arxiv.org/abs/2206.11893)
- Gu and Dao (2023), [Mamba](https://arxiv.org/abs/2312.00752)
- Warden (2018), [Speech Commands](https://arxiv.org/abs/1804.03209)

## Notes

Written for the *Advanced Deep Representation Learning* course at the Indian Institute of Science, 2026. Datasets and checkpoints are not included.
