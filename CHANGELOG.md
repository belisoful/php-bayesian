# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-29

The first release: the algorithms and storages of `belisoful/prado-bayesian` 0.2 as a library
that needs no framework.

### Added
- Multinomial, Bernoulli and complement Naive Bayes; word, n-gram, regular-expression and chained
  tokenizers; multi-label tagging; recommendation; TF-IDF; temperature and Platt scaling;
  confusion matrix, classification and calibration metrics.
- Storage in memory, files, SQL (SQLite, MySQL/MariaDB, PostgreSQL) and Redis, whole or per token,
  and a converter from the one layout to the other.
- `Storage\Sql\ConnectionInterface`, through which the SQL storage reaches its database, and
  `Storage\Sql\PdoConnection`, which implements it for a DSN or an existing PDO.
- Exceptions that implement `Exception\BayesianException`, with the error codes of
  `prado-bayesian`.

### Changed from prado-bayesian 0.2
- Class names lose their `T` and `Bayesian`, and interfaces end in `Interface`:
  `TSqlBayesianStorage` is `Storage\SqlStorage`, `IBayesianStorage` is `Storage\StorageInterface`.
- A saved model names its tokenizer `word`, `ngram`, `regex` or `chain` rather than by its PHP
  class, and its `formatVersion` is 2. Models saved by `prado-bayesian` 0.1 and 0.2 load and score
  the same, but those releases refuse a model saved by this one: upgrade every process that shares
  a store before one of them saves. The rows in SQL and the keys in Redis are laid out as before.
- MySQL key columns are binary, so words and names that differ only in case or accents are no
  longer one. `SqlStorage::getUpgradeTableSql()` returns the statements for existing tables; it
  needs the character set the application connects with.
- A document has at most 1 MiB of text and 10,000 different tokens, unless
  `setMaxDocumentBytes()` and `setMaxDocumentTokens()` say otherwise. This holds for models saved
  by `prado-bayesian` too, which scored larger documents. An n-gram is at most 255 wide.
- `save()` on a loaded per-token model stores its settings, such as a calibration, and training
  writes leave them alone; it used to throw.
- `TokenStorageInterface::applyDeltas()` takes several categories, and `saveTokenMeta()` is new.
  A tagged document is counted under all its labels in one atomic write.
- Loading a model configures a copy of the classifier's tokenizer, not the one it was given.
- `list()` returns strings in byte order from every storage.

### Fixed since prado-bayesian 0.2
- Withdrawing a document with words its category never had made the category's token total too small
  in SQL and Redis. Rows left at zero are now removed.
- A model that could not be loaded left the classifier with parts of it, and a damaged one could end
  in a PHP error. Both now throw an exception of this library and change nothing.
- Redis: a refused read passed for a missing model and some refused writes for success; a model could
  take the key of the index; saving or upgrading beside a trainer could lose or resurrect counts;
  clients with a key prefix or a serializer mixed up per-token models.
- SQL: deleting a per-token model was not atomic; a failed read after a commit looked like a failed
  write; tokens with a null byte could not be stored in PostgreSQL.
- Words the model does not know no longer slow down scoring and recommending when they are chosen to
  collide in PHP's arrays.
- N-grams of accented text took time in proportion to the square of its length.
- `FileStorage::list()` returned nothing when the directory's name held a bracket.
- Database and Redis passwords could appear in stack traces and dumps.
