# Final presentation: Austria or Australia?

**Target:** 11 slides, about 9 minutes 40 seconds at normal speaking speed. The time marks are editing targets, not a guarantee of recorded length. Record and check the exported video at 1× speed; trim pauses or words if it reaches 10:00.

**For recording:** Use the finished `slides.pdf` and the matching slide scripts below. An automatically generated NotebookLM video may shorten or change the narration; the five-minute draft does not meet the course's ten-minute target. Record the script at normal speed and time the exported video.

## Slide 1 — Can CLIP tell Austria from Australia? (0:00–0:35)

**On slide:** Title; one Austrian and one Australian Country211 example, if available from the dataset; subtitle: “Country recognition or familiar visual cues?”

**Script:** “Austria and Australia sound similar, but their photos often look quite different. We wanted to know whether a pretrained vision-language model can distinguish them from images, and what it relies on when it does. Our model is CLIP ViT-B/32. It compares a photo with text descriptions and picks the description with the higher similarity. We studied its behavior first, then opened the model to investigate what it had learned.”

## Slide 2 — Problem and motivation (0:35–1:25)

**On slide:** The research question, CLIP's image–text scoring, and Country211 geotagged photos.

**Script:** “Austria and Australia are easy to confuse by name, but they are very different places. The harder question is what a model learns from photos labeled with those country names. CLIP compares a photo vector with text prompt vectors, then selects the closer prompt. It might recognize landmarks, rely on broad scene cues such as mountains or beaches, or react to the exact words we give it. Country211 gives us geotagged photos to test those possibilities. We want to know when a correct answer reflects useful place evidence, and why errors appear when a photo has no obvious country cue.”

## Slide 3 — One model, two pairs, two phases (1:25–2:10)

**On slide:** Simple two-by-two matrix: Phase I, behavior from inputs and outputs; Phase II, representations and explanations. Pair 1: AI-aided in Phase I, human-only in Phase II. Pair 2: human-only in Phase I, AI-aided in Phase II. Model: `openai/clip-vit-base-patch32`; data: Austria and Australia from Country211.

**Script:** “Both pairs used the same pretrained CLIP model and the Austria and Australia classes from Country211. We did not train or fine-tune the model. Phase I asked how it behaves when we change the text labels and inspect predictions. Phase II asked what its image representations, neurons, and visual explanations reveal. The pairs switched AI-assistance roles between phases: Pair 1 used generative AI in Phase I, while Pair 2 used it in Phase II. Their analyses were separate, so they offer complementary views rather than identical replications. Pair 1 analyzed 500 cached photos in its language-shift and Grad-CAM work; Pair 2’s notebook analyzed 600 photos across train, validation, and test splits.”

## Slide 4 — Phase I: wording changes predictions (2:10–3:00)

**On slide:** `../Pair 1/AI4Vis/language_shift_scatter.png`; small inset or label for Prediction Explorer. Highlight the 93 points that change class between English and German country names.

**Script:** “Pair 1 compared prompts containing English country names, Austria and Australia, with German names, Österreich and Australien. The Language Shift plot puts each photo’s Austria score under the English names on one axis and the German names on the other. Ninety-three of its 500 photos switched prediction, all from Austria to Australia when the names changed to German. The Prediction Explorer let the pair inspect individual photos and compare label sets, so the scatter pattern could be checked against actual examples. This established our main Phase I question: why can a text change flip the answer when the photo itself is unchanged?”

## Slide 5 — Phase I: errors depend on the prompt (3:00–3:45)

**On slide:** Table of correct-prediction counts from the notebook confusion matrices: English names (205 AT, 284 AU) and English photo template (231 AT, 267 AU), across 600 images.

**Script:** “Pair 2 independently scored 600 images across the train, validation, and test folders with five prompt conditions. The confusion matrices show substantial differences. With bare English country names, 205 of 300 Austrian photos and 284 of 300 Australian photos were correct. The English photo template improved the Austrian count to 231 but reduced the Australian count to 267. Across both countries, that template got 498 of 600 right, or 83 percent. Its 102 errors became the baseline for Pair 2’s Phase II analysis. The notebook calls these ‘test’ scores, although it evaluates all three dataset splits. The two-way softmax values also are not calibrated probabilities.”

## Slide 6 — Phase I: ambiguous scenes (3:45–4:30)

**On slide:** Pair 2’s midpoint findings: 69 Austrian versus 33 Australian errors under the English photo template; 314 photos in four content-poor groups.

**Script:** “Pair 2’s submitted midpoint analysis went beyond an accuracy table. Under the English photo template, 69 Austrian photos and 33 Australian photos were wrong. Its earlier image-space exploration found 314 photos in four groups with little clear place information, including scenes such as concerts and windows. Those groups held about 80 percent of its errors. The examples suggested that CLIP sometimes used scene stereotypes, such as snow or wildlife, when location evidence was weak. These are Phase I findings from the midpoint deck. Phase II tested them more directly by looking at image embeddings and selected neurons.”

## Slide 7 — Pair 1: where CLIP looks, and what clustering misses (4:30–5:20)

**On slide:** Cropped spectra from `../Pair 1/Vis4AI/figures/spray_expected_vs_actual.png`: three clusters in the synthetic control, one in the real English-Austria run. The same one-cluster result held in the other three real runs.

**Script:** “In Phase II, Pair 1 generated Grad-CAM maps showing which parts of each photo contributed to a country prompt. CLIP ViT-B/32 gives a coarse seven-by-seven patch map. They then applied SpRAy: normalize the maps, connect similar maps, inspect the graph spectrum, and cluster them. A synthetic control with three fixed hot spots produced three clusters, which checked the pipeline. The real maps formed one cluster across the four country-and-language runs. This is a useful negative result: the available maps did not reveal a repeated, fixed-location cue across these photos. It does not show that CLIP ignores visual content; the same object can appear in different patches in different photos.”

## Slide 8 — Pair 1: the text changes while attention stays similar (5:20–6:10)

**On slide:** `../Pair 1/Vis4AI/figures/en_vs_de_austria_flips_avg.png` with the prompt distances from `../Pair 1/Vis4AI/figures/prompt_embedding_space.png` stated beside it.

**Script:** “Pair 1 then focused on the 93 photos that flipped from Austria to Australia under German names. For these photos, the English and German Grad-CAM maps stayed highly similar: CLIP generally looked at the same image patches even when its answer changed. The text-side investigation gives a complementary explanation. CLIP tokenizes Austria and Australia as single tokens, but splits Österreich into three tokens and Australien into two. Their resulting prompt vectors move in the model’s 512-dimensional shared space. Since the photo vector stays fixed, changing the candidate text vectors moves the decision boundary. The figures show an association between tokenization, prompt distance, and prediction changes; they do not prove token splitting alone caused every flip.”

## Slide 9 — Pair 2: image groups reveal weak country cues (6:10–7:20)

**On slide:** Readable table of selected subgroup sizes and error rates from notebook cells 24 and 28–30; note the weak silhouette scores and subgroup correlation results.

**Script:** “Pair 2 used CLIP’s 512-dimensional image embeddings for all 600 photos. It clustered images within each country, inspected montages to name the groups, and compared similarities between groups. The nine visual groups included Austrian mountains and old towns, and Australian coast and bush. The clusters were weakly separated: silhouette scores were only 0.05 for Austria and 0.07 for Australia, so these labels are exploratory. Errors were concentrated in more generic content. Austrian interiors and details had a 47 percent error rate, while alpine mountains had about 5 percent. Across the nine groups, error rate correlated with lower within-group similarity, Spearman rho minus 0.88. Similarity to the closest group in the other country correlated much less with errors, rho minus 0.09. This points toward missing distinctive cues, but cannot by itself establish the cause of an error.”

## Slide 10 — Pair 2: neuron evidence tests that explanation (7:20–8:25)

**On slide:** Pair 2 notebook’s neuron-evidence scatter from cell 41 and the error-category counts: 67 missing only; 21 missing plus false; 14 false only; 102 total errors.

**Script:** “The second Pair 2 technique inspected neurons in CLIP’s final vision blocks. The analysis selected neurons that activated on a country’s photos and pushed the Austria-versus-Australia decision in that country’s direction. Example image crops suggested responses to alpine or old-town scenes and German text for Austria, and coastal or recognizable Australian scenes for Australia. The generic groups activated little country-specific evidence. Pair 2 then classified its 102 errors using the selected neurons: 67 had only weak evidence for the correct country, 21 combined that with raised wrong-country evidence, and 14 had raised wrong-country evidence alone. Thus 88 of 102 errors involved weak correct-country evidence. These are associations within a selected neuron set, not a causal intervention on the model.”

## Slide 11 — What the two investigations taught us (8:25–9:40)

**On slide:** Three takeaways: “Distinctive scenes help”; “Generic scenes leave weak evidence”; “Prompt wording moves the boundary.” AI4Vis reflection below: “AI broadened ideas and accelerated code; verification exposed errors.”

**Script:** “The pairs approached the same problem from different directions. Pair 1 showed that language can move CLIP’s decision without much change in the image regions highlighted by Grad-CAM. Pair 2 showed that image embeddings and selected neurons often contain strong country cues for distinctive scenes, while generic scenes leave weaker evidence. We cannot reduce every mistake to one mechanism, but these results fit together: the image may offer little decisive country evidence, and a changed text prompt can then change which side wins. The AI-assisted work helped generate analysis ideas and code. It also created verification work: Pair 2’s AI-use record describes outdated-code assumptions, a neuron-selection logic error, and interpretations made before all figures were shared. Pair 1’s reflection describes how even lighter AI use in its human-only phase blurred the boundary between lookup, review, and analysis. Our practice was to inspect images, run code on real outputs, and treat AI explanations as hypotheses. Thank you.”

## NotebookLM prompt (production instruction; do not narrate)

> Use the attached `slides.pdf` and `script.md` as the sole sources for this presentation. Follow the eleven-slide order already in the deck. Include the problem-and-motivation slide and Pair 2's Phase I findings. Use each slide's script section as its narration, preserving the figures, numbers, caveats, and pair attribution. Do not summarize the script into a five-minute overview. Do not add a host conversation, new claims, extra slides, occlusion findings, or invented AI interactions. Do not call the 600-image analysis a held-out test: it includes train, validation, and test images. State that the Phase II image groups have weak silhouette scores of 0.05 and 0.07, and that neuron evidence is observational. Aim for 9 minutes 20 seconds to 9 minutes 40 seconds at normal speaking speed, with no speed-up. If the tool cannot follow the script or control duration precisely, use the slides for a separate recording of the supplied script. The exported video must be timed at 1× speed and be strictly shorter than 10:00.

## Evidence and assembly notes

- Pair 1 source: `../Pair 1/AI4Vis/Language shift.py`, `../Pair 1/AI4Vis/Prediction explorer.py`, `../Pair 1/Vis4AI/talk_notes.md`, and the figures named above.
- Pair 2 source: `../Pair 2/country211-clip.ipynb`, especially cells 16–17, 25, 28–29, and 40–44. Its figures are embedded in notebook outputs; export only the selected plots for the deck.
- AI-use source: `../ai-interactions/Record-of-AI-Use.md`, `../ai-interactions/2026-11-07_review-of-prediction-explorer.md`, `../ai_reflection_midpoint.md`, and `../ai_reflection_phase2.md`.
- The Phase II AI-use record mentions occlusion, but the available Pair 2 notebook does not contain an occlusion analysis. Do not present one.
- The script is an evidence-based draft for the group to review and record. It is not a recording or a reconstructed account of undocumented AI conversations.
