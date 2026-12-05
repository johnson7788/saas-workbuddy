# MuSiQue seed corpus

`musique_corpus.json.gz` is the 11,656-passage corpus from the official
MuSiQue 1,000-question split used in the SAG2 reproduction. It is bundled so the
SAG2 app can demonstrate retrieval without a separate download.

- Source: HippoRAG 2 release, revision `5ec05b38deecc3318bb432c69865959c56058990`
  (`osunlp/HippoRAG_2`, `musique_corpus.json`)
- Upstream dataset: MuSiQue (Trivedi et al., 2022); check the upstream license before redistribution.
- This file contains only the corpus (`title`, `text`); questions and gold
  labels are not bundled. See the MuSiQue license before redistributing.
