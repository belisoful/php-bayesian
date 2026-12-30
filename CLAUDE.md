# php-bayesian

Bayesian text classification with no runtime dependencies. Namespace `Belisoful\Bayesian\`
(PSR-4 → `src/`), PHP 8.2 and later. `prado-bayesian` is meant to wrap this library; the
algorithms live only here.

## Facts to keep

- **A saved model must load and score the same in every later release.** `tests/fixtures/v*` hold
  models saved by `prado-bayesian` 0.1.0 and 0.2.0 with the scores those releases computed, and
  `SavedModelsTest` compares them, 0.2.0's to the last bit (within 1e-14 on Windows). Never regenerate a fixture to make a
  test pass; add a directory for a new release with `tests/fixtures/generate.php`.
- A change to the payload raises `NaiveBayesClassifier::FORMAT_VERSION`; a change to the SQL or
  Redis rows raises that storage's `TOKEN_LAYOUT_VERSION`. The older one is still read.
- `TokenizerFactory::FORMER_CLASSES` is the only place in `src` that names PRADO classes; a test
  holds the rest of `src` to that. Its entries stay.
- `Storage\Sql\ConnectionInterface` holds no SQL and `SqlStorage` no PDO. `inTransaction()`
  answers for the connection object, not for the driver: true after a refused commit (the work is
  repeated), false once a commit took effect (it never is).
- Every write in token mode is an increment inside one transaction, with locks taken in one order:
  the vocabulary rows, then the token rows, sorted. `TokenConcurrencyTest` trains from four
  processes on each backend.
- An error is a code in `Exception\Messages::TEMPLATES`. Codes are public API.
- `@since` carries the version a symbol ships in.

## Checks

`composer fulltest`, with MySQL, PostgreSQL and Redis running for a change to a storage (variables
in `tests/Support/Backends.php`). `BAYESIAN_PDO_EMULATE` set to `0` and to `1` covers both kinds
of prepared statement.
