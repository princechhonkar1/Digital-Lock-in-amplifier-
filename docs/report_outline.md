# Report outline

Write the prose yourself; the points below are what to cover. All numbers so far are
simulated or calculated. No real recording has been analysed.

1. **Introduction**: weak signals, problem statement, objectives.
2. **Theory**: guide sections 2-5 (equations, derivation, ENBW).
3. **Design and method**: block diagram (tone + noise, mixers, anti-alias, decimator,
   FIR, A and phase), the two-stage decision, parameters, seeds, trial counts.
4. **Results**
   - SNR calibration (01) and filter responses (02).
   - Error vs input SNR (03, simulated).
   - Noise rejection (04, simulated) against theory, and settling time (calculated).
   - Frequency offset and beating (05).
   - Detector comparison (06).
   - Real recording (07): add only after you run it.
5. **Discussion**: why 10x narrower bandwidth gives about 10 dB and 10x slower settling;
   window vs remez; why the band-pass phase matches the lock-in; why its amplitude fails;
   FFT assumptions.
6. **Limitations**: known frequency, white-noise theory, constant amplitude, clock offset,
   uncalibrated microphone, finite trials.
7. **Conclusion**.
8. **Future work**: PLL reference tracking, harmonics, streaming operation, IIR or CIC stages.
