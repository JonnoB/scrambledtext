# Citation and reproducing the paper

## Citation

If `scrambledtext` is useful in your work, please cite the article published in the
*International Journal on Document Analysis and Recognition* (IJDAR):

> *Scrambled text: training Language Models to correct OCR errors using synthetic data.*
> International Journal on Document Analysis and Recognition.
> <https://doi.org/10.1007/s10032-025-00522-0>

A preprint is on [arXiv](https://arxiv.org/abs/2409.19735).

## Reproducing the paper

The code for the paper is in two repositories:

- [scrambledtext_analysis](https://github.com/JonnoB/scrambledtext_analysis)
- [training_lms_with_synthetic_data](https://github.com/JonnoB/training_lms_with_synthetic_data)

The paper used version 0.1 of this library. Version 0.2 fixed bugs in how the tables are
learned and changed how the targets are met (see the [changelog](changelog.md)), so its
output differs. To reproduce the paper's results exactly, install version 0.1:

```bash
python -m pip install "git+https://github.com/JonnoB/scrambledtext@9a09972"
```

Version 0.1 imports `pkg_resources`, which comes with setuptools, so on Python 3.12 or
later install setuptools too (`python -m pip install "setuptools<81"`).
