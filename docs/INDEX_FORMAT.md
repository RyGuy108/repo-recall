# Native index formats

RepoRecall's persisted indexes are rebuildable artifacts, not a replacement for the corpus. Each
format is deliberately narrow, versioned, and little-endian. Readers reject unsupported versions,
invalid sizes, invalid posting order, truncated data, and trailing bytes.

## Sparse index (`.rrbm25`)

The sparse file starts with the eight-byte `RRBM251\0` signature and stores:

1. format version and reserved flags;
2. BM25 `k1`, `b`, document count, vocabulary count, posting count, and average document length;
3. the document-length array and document identifiers in exact corpus order;
4. lexicographically ordered terms, each followed by document frequency and postings;
5. each posting's strictly increasing corpus row index and term frequency.

Loading reconstructs the immutable query structure without tokenizing the corpus. The CLI validates
every stored document identifier against the supplied corpus before using posting row indexes.

## Dense index (`.rrdense`)

The dense file starts with the eight-byte `RRDENS1\0` signature. Its fixed 64-byte header stores the
version, endianness marker, document count, dimensions, identifier-section size, and aligned vector
offset. It is followed by:

1. every length-prefixed document identifier in exact corpus order;
2. zero padding to a 64-byte boundary;
3. a row-major matrix of normalized IEEE-754 32-bit vectors.

The loader validates every document identifier against the current corpus before exposing the
matrix. On supported POSIX systems the entire file is mapped read-only, while scoring accesses the
aligned matrix in place. Query vectors are normalized at search time.

## Compatibility policy

The version is part of each signature and is currently `1`. A change to field meanings, ordering,
or required validation creates a new format version. New readers do not silently reinterpret old
files, and writers never emit host-native structs whose padding or byte order could vary by
compiler.
