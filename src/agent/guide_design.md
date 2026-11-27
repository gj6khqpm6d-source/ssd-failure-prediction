# Designing a view

Rules in our own words, informed by: the `dataviz` skill; dataviz-principles (Cédric Scherer, MIT);
scientific-visualization (K-Dense, MIT).

1. **Who and what.** The reader is an engineer deciding about a drive. Write the one thing they should take away
   before choosing a chart. If you cannot, add nothing.
2. **Is it already clear?** If the report's own charts show it, add nothing. A sentence may be better than a chart.
3. **Choose by the question.**

   | Question | Chart |
   |---|---|
   | How much has it grown? | growth |
   | Is it moving away from the fleet? | line with reference "fleet" |
   | How unusual is this value? | histogram |
   | Which drives are unusual? | position |
   | What changed since the previous log? | dumbbell |
   | Did the drives change together? | events, or heatmap when the size matters |
   | Which signal moved first? | timeline |

4. **Highlight one, grey the rest.** At most three coloured series; beyond that, use `highlight`.
5. **One message per view.** A second panel must support the same message.
6. **The title says the message**, in plain words, no stronger than the data. "Appears in the first log after the gap",
   not "happened in the gap".
7. **Show contrary evidence.** Do not choose a window that hides it.
8. **Say how common it is.** Some ordinary drives look abnormal by chance; cite that rate when the sign is weak.
