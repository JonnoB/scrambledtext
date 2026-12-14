# Citation and reproducing the paper

## Citation

If `scrambledtext` is useful in your work, please cite the article published in the
*International Journal on Document Analysis and Recognition* (IJDAR):

> *Scrambled text: training Language Models to correct OCR errors using synthetic data.*
> International Journal on Document Analysis and Recognition.
> <https://doi.org/10.1007/s10032-025-00522-0>

## The bundled tables

The bundled tables are learnt from evaluation datasets 2 and 3 of OverProof. If you use
them, please also cite:

> Evershed, J., Fitch, K.: *Correcting noisy OCR: context beats confusion.* In:
> Proceedings of the First International Conference on Digital Access to Textual Cultural
> Heritage (DATeCH '14), pp. 45–51. Association for Computing Machinery, New York (2014).
> <https://doi.org/10.1145/2595188.2595200>

## The example OCR

The ground truth of [`load_example_ocr`][scrambledtext.load_example_ocr] is from the NCSE v2
dataset, licensed CC BY 4.0. If you use it, please cite:

> Bourne, J.: *Reading the unreadable: creating a dataset of 19th century English
> newspapers using image-to-text language models.* Digital Scholarship in the Humanities,
> 41(1), pp. 22–40 (2026). <https://doi.org/10.1093/llc/fqaf151>

## Reproducing the paper

The code for the paper is in two repositories:

- [scrambledtext_analysis](https://github.com/JonnoB/scrambledtext_analysis)
- [training_lms_with_synthetic_data](https://github.com/JonnoB/training_lms_with_synthetic_data)

The paper used version 0.1 of this library. Version 0.2 fixed bugs in how the tables are
learned and changed how the targets are met (see the [changelog](changelog.md)), so its
output differs. To reproduce the paper's results exactly, install version 0.1:

```bash
python -m pip install "git+https://github.com/THE-3TC/scrambledtext@9a09972"
```

Version 0.1 imports `pkg_resources`, which comes with setuptools, so on Python 3.12 or
later install setuptools too (`python -m pip install "setuptools<81"`).
