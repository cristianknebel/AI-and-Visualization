# Phase II Talk Notes (Pair 1)

Notes for a ~3-minute talk over the PNGs in `figures/`. Exact numbers are on
the plots. Each section puts the main point first, followed by extra detail
you can read or skip on the fly.

| Part | Topic | Figure |
|---|---|---|
| 1 | Starting point and `7x7` grid | (Grad-CAM heatmaps) |
| 2 | SpRAy pipeline and why it failed | `spray_expected_vs_actual.png` |
| 3 | Flipped photos in EN and DE | `*_flip_example.png`, `*_flips_avg.png` |
| 4 | CLIP tokenizer and prompt space | `prompt_embedding_space.png` |

---

## 1. Starting point

- At the midpoint, CLIP got most of the 500 photos right with English country
  labels (`Austria / Australia`) inside the prompt `"a photo i took in {}."`.
  Changing only the country word to German (`Österreich / Australien`) pushed
  scores toward Australia and flipped 93 predictions.

- We already had Grad-CAM heatmaps for all 500 photos with the English
  prompts. Each heatmap shows where CLIP looks in one photo.

- The main question was how CLIP gets high accuracy in English, and whether
  the heatmaps show repeating patterns like snow, lakes, beaches, or
  buildings.

- Midpoint feedback asked us to cluster the heatmaps across all 500 photos.
  In the lecture slides, that method is **SpRAy** (Lapuschkin et al. 2019).

- CLIP ViT-B/32 splits each `224x224` photo into `32x32` patches, so the
  actual heatmap is `7x7`. Upscaling to `224x224` only adds interpolated
  pixels. We saved the raw `7x7` heatmaps for both countries as `.npy` files,
  and ran the same export for the German prompts.

---

## 2. SpRAy and why the output tells us little here

> **Show:** `figures/spray_expected_vs_actual.png`

### Main point (read this first)

> **Point:** Column 1 top to bottom, then sweep across Columns 2 to 5.

- Column 1 tests the code on fake heatmaps with 3 fixed `3x3` hot spots. The
  spectrum, the cluster averages, and t-SNE all recover 3 clusters. So the
  code works.

- On all four real CLIP runs (`EN Austria`, `DE Österreich`, `EN Australia`,
  `DE Australien`), the same code gives 1 cluster and one round t-SNE cloud.

- This is a negative result. It rules out fixed-corner shortcuts on our
  photos. How CLIP tells Austria and Australia apart in English stays open.

### How SpRAy works (optional detail)

1. Normalize each `7x7` heatmap so its 49 patches sum to 1. That puts all
   heatmaps on the same scale.

2. Flatten each heatmap to 49 numbers and connect each photo to its 10
   nearest Euclidean neighbors. Average both directions so edges are
   symmetric (`0`, `0.5`, or `1`).

3. Compute the normalized graph Laplacian and sort its first 20 eigenvalues
   smallest to largest.
   - Zero eigenvalues count the connected components of the graph
     (von Luxburg 2007, Prop. 4 for the normalized Laplacian).
   - Small eigenvalues before a large jump (eigengap) point to weakly
     connected clusters. The biggest jump sets the cluster count.

4. Run spectral clustering with that cluster count. Convert edge weights to
   distances (`1 / (w + eps)`) and project to 2D with t-SNE.

### Reading the real runs

> **Point:** Column 2 top (spectrum), middle (`Photo 1..3` to `All avg`), and
> bottom (t-SNE).

- Only one eigenvalue is zero. The second eigenvalue ($\lambda_2$, the
  normalized version of Fiedler's 1973 algebraic connectivity) jumps well
  above zero. All 500 heatmaps form one connected graph.

- Individual photos light up different patches. Averaging all 500 heatmaps in
  one cluster cancels them out into an almost flat `All avg` panel.

### Why SpRAy fails to explain how CLIP sees these photos

- A Grad-CAM heatmap is a coarse 49-number summary of one photo. Running
  k-NN, spectral clustering, t-SNE, and averaging on top of that summary
  compresses it even further, so the photo content is gone.

- A `7x7` heatmap only stores which grid patches are active. Snow, lakes,
  beaches, or buildings appear in different places from photo to photo, so
  two photos where CLIP looks at snow light up different patches.

- SpRAy worked on horse photos in Lapuschkin et al. (2019) because those
  photos had a copyright tag in the same corner. Clustering by position found
  that corner tag. Country211 photos have no fixed corner tag.

- Each heatmap also depends on which country prompt we ask about (`Austria`
  vs `Australia`). Clustering only patch positions misses what CLIP sees
  inside those patches.

---

## 3. Flipped photos in EN and DE

> **Show:** `figures/en_vs_de_austria_flip_example.png`, then
> `figures/en_vs_de_austria_flips_avg.png`
> *(Optional: the matching `australia` pair covers the other 22 flips.)*

- Next, we looked directly at the 93 photos whose prediction flipped from
  English to German. All 93 flipped from Austria to Australia: 71 true
  Austrian photos (shown here) and 22 true Australian photos.

- Question: when the German country word flips the prediction, does CLIP look
  at a different part of the photo?

> **Point:** Middle column of `en_vs_de_austria_flip_example.png`, top vs
> bottom.

- The script picked this photo automatically by largest score swing. On this
  photo, the prediction flips from Austria to Australia. The heatmap still
  lights up almost the same patches.

> **Point:** Right panel (`DE - EN`) of `en_vs_de_austria_flips_avg.png`.

- Using the Austria/Österreich heatmaps of those 71 photos, we average EN and
  DE separately, then subtract them (`DE - EN`) on the same color scale. The
  difference plot is almost all white.

- Per-photo correlation checks confirm the same pattern before averaging:
  each flipped photo's EN and DE heatmaps stay highly correlated, and usually
  peak on the same `7x7` patch. (The other 22 Australian flips behave the
  same way.)

- CLIP looks at almost the same patches in both languages.

---

## 4. CLIP tokenizer and prompt space

> **Show:** `figures/prompt_embedding_space.png`

### How CLIP scores a photo

- CLIP maps every photo and every text prompt to a length-1 vector in the
  same 512-dimensional space.

- The score is cosine similarity, which is the cosine of the angle (dot
  product) between the two length-1 vectors. Whichever prompt vector points
  closer to the photo vector wins.

- Besides `Austria / Österreich` and `Australia / Australien`, we added two
  controls inside the same `"a photo i took in {}."` prompt. `Germany /
  Deutschland` is a common German name. `Japan / Japan` is spelled the same
  in both languages, so its shift is zero.

### Left panel: tokenizer splits

> **Point:** Red (`Österreich`) and blue (`Australien`) token boxes.

- CLIP was trained mostly on English text, so its tokenizer rarely saw some
  German country names.

- `Austria`, `Australia`, `Germany`, `Deutschland`, and `Japan` each become 1
  token.

- The rarer German names split apart: `Österreich` becomes 3 tokens (`Ã¶`,
  `ster`, `reich`), and `Australien` becomes 2 tokens (`austr`, `alien`).

- Putting those split tokens together moves the German prompt vector away
  from the English prompt vector.

### Middle panel: exact 512-D distance

> **Point:** Red and blue bars vs gray and green control bars.

- Cosine distance (`1 - cosine similarity`) in the full 512-D space tracks
  the token splits.

- `Germany` to `Deutschland` still moves a little at 1 token because CLIP's
  training data is mostly English. Splitting into 2 tokens (`Australien`) and
  3 tokens (`Österreich`) makes the shift bigger. `Japan` stays at zero.

- Because the photo vectors stay fixed, moving the prompt vectors shifts the
  decision boundary across all 500 photos.

### Right panel: 2D PCA

> **Point:** Red arrow (`Austria -> Österreich`) and pinned green ring
> (`Japan = Japan`).

- PCA centers the 7 prompt vectors, finds the two perpendicular directions
  where they spread out the most (the eigenvectors of the two largest
  covariance eigenvalues), and projects the prompts onto that 2D plane.

- Because a 2D plot loses some distance information, the exact 512-D
  distances are right next to it in the middle panel.
