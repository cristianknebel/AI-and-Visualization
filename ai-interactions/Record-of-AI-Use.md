# Phase 2: Record of AI Use
Made by: Shamekh Al-Suwi k12146739, and Eiman Mohamed k12249316

We used Claude to plan the phase 2 analysis, help on writing the code, interpret and paraphrase our output.

## Important prompts

* Give suggestions for analysis we can do with a difficulty.
* Generate the code for the visualisation and correct it.
* improve the findings.

## Accepted, modified and rejected suggestions

* First similarity heatmap accepted, because it builds on Phase 1 work.
* The country neurons accepted and been corrected during the work. The correction comes because Neuron level was missing and the first selection rule was wrong.
* The occlusion strategies was accepted and extanded during the work.

## Failure patterns

1. **Outdated code assumed:** the AI cells for an older version of our phase 1 code, causing a `NameError`.
2. **Code that runs but is wrong:** tests on mock data missed a logic error in 2dn point neuron selection; only the neuron images revealed it.
3. **Answers from partial input:** group names were given for one country before the second gifure was shared.
4. **Over-scoping:** 15 suggested analyses analysis against short time; we used three.

## Best practices

1. **Share the exact code you run.**
2. **Run one step at a time** and send real outputs back.
3. **Inspect example images,** not only tables.
4. **Treat AI explanations as hypotheses** and test them.
