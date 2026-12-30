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
  a store before one of them saves. The SQL and Redis layouts are unchanged.
