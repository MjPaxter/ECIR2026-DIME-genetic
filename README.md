# ECIR2026-DIME-genetic
This is the repository for the paper titled "When Reducing Representations Improves Performance" presented at the European Conference on Information Retrieval (ECIR) 2026, where it received a Best Paper Honorable Mention.

The work investigates how different dimensions of dense neural representations contribute to retrieval effectiveness in Information Retrieval. Building on previous Dimension IMportance Estimators (DIMEs), we relax the common assumption that embedding dimensions are independent and instead employ genetic algorithms to identify optimal subsets of dimensions. Our results show that carefully selected subspaces can substantially improve the retrieval effectiveness of state-of-the-art dense retrieval models. We further demonstrate that certain subsets of dimensions generalize across queries and datasets, enabling improved cross-dataset retrieval performance without loss of effectiveness.

You can cite this work using the following BibTeX reference:
```
@inproceedings{DBLP:conf/ecir/PasinFFPT26,
  author       = {Andrea Pasin and
                  Guglielmo Faggioli and
                  Nicola Ferro and
                  Raffaele Perego and
                  Nicola Tonellotto},
  editor       = {Ricardo Campos and
                  Adam Jatowt and
                  Yanyan Lan and
                  Mohammad Aliannejadi and
                  Christine Bauer and
                  Sean MacAvaney and
                  Avishek Anand and
                  Zhaochun Ren and
                  Suzan Verberne and
                  Nan Bai and
                  Masoud Mansoury},
  title        = {When Reducing Representations Improves Performance},
  booktitle    = {Advances in Information Retrieval - 48th European Conference on Information
                  Retrieval, {ECIR} 2026, Delft, The Netherlands, March 29 - April 2,
                  2026, Proceedings, Part {I}},
  series       = {Lecture Notes in Computer Science},
  pages        = {466--480},
  publisher    = {Springer},
  year         = {2026},
  url          = {https://doi.org/10.1007/978-3-032-21289-4\_30},
  doi          = {10.1007/978-3-032-21289-4\_30},
}
```
