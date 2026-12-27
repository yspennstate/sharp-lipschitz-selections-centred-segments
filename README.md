# The sharp Lipschitz constant for selections through a prescribed point of centred segments

[Paper (PDF)](paper/main.pdf)

Zenodo: [doi:10.5281/zenodo.24708270](https://doi.org/10.5281/zenodo.24708270) (all versions).

Yitzchak Shmalo, Einstein Institute of Mathematics, The Hebrew University of Jerusalem.

Let F be an L-Lipschitz map, for the Hausdorff distance, from a convex subset of a Euclidean space to segments that
share a midpoint m, and let b be a point of F(p) at distance alpha a(p) from m, where a(p) is the half-length of F(p).
The paper shows that F has a selection S with S(p) = b and Lipschitz constant at most alpha L coth(pi), and that the
factor coth(pi) = 1.0037418... cannot be lowered, already for maps from the closed unit disk of the plane to segments
in the plane. When the domain or the target is one-dimensional the sharp factor is 1.

The upper bound reduces, by Helly's theorem on the line, to moving the endpoint around closed polygons; a polygon on
which the endpoint comes back reversed winds around a point where the segment degenerates, and a scalar transport
along it costs exactly the factor coth(pi). The lower bound is one explicit loop and a one-variable energy
minimisation.

- `paper/main.tex`, `paper/main.pdf`: the paper (amsart, 11 pages).
- `code/check_spiral.py`, `code/check_spiral.out`: checks that the extremal map is 1-Lipschitz and computes the
  discretised selection energy against alpha coth(pi).
- `code/check_transport.py`, `code/check_transport.out`: integrates the transport of Section 5 on the extremal loop at
  speeds just below, at and above coth(pi), and on random loops.

The scripts need Python 3 and NumPy: `python code/check_spiral.py`, `python code/check_transport.py`.

`SHA256SUMS` lists the hashes of the files above.
