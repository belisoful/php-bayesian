# Storage backends

A trained model is worth persisting: training is the expensive part, and a classifier that has
to relearn on every request is not useful. `StorageInterface` is the seam that makes the
persistence a choice of one object rather than a code change.

## The contract

```php
interface StorageInterface
{
    public function save(string $name, array $payload): void;
    public function load(string $name): ?array;
    public function exists(string $name): bool;
    public function delete(string $name): void;
    public function list(): array;
}
```

The **payload is opaque** to the storage. It is a JSON-serializable array the classifier
produced and is responsible for parsing back, so each backend picks the encoding that suits it:
a single JSON blob for the file and in-process backends, a text column for SQL, a string value
for Redis.

Behavior every backend shares:

- `load()` returns `null` for an unknown name — and also for a payload that is present but not
  valid JSON. A corrupt model reads as a missing one; it does not throw.
- `delete()` on a name that is not stored is a no-op.
- `list()` returns names as strings **in byte order**, whichever the backend.
- Names are compared exactly: `Alice` and `alice` are two models. The one exception is
  `FileStorage` on a file system that ignores case or normalizes accents, as on macOS and Windows.
- A payload that cannot be JSON-encoded throws `bayesian_storage_encode_failed` rather than
  storing an empty record. (The in-process backend is the exception: it stores the array
  as-is and never encodes.)
- Every payload carries a `formatVersion` (currently `2`). A payload from a newer format than
  the installed release is refused with `bayesian_model_format_unsupported` rather than misread.
  Format 1 is what `prado-bayesian` 0.1 and 0.2 wrote; it is read, and saved again as format 2.
  See [Models saved by prado-bayesian](#models-saved-by-prado-bayesian).
- A model whose numbers cannot be counts is refused with `bayesian_model_damaged`. A `load()` that
  is refused, for any reason, leaves the classifier with the model it had.

## Concurrency

Which backend and mode you choose decides whether more than one process may train a model.

**Payload mode is single-writer.** In the in-process, file, SQL-payload and Redis-payload
layouts a save replaces the whole model, so two processes that each load, train and save the
same model lose one another's documents: the last writer wins, silently. Reading is always safe
(the file backend renames a complete file into place; SQL and Redis replace one value), and one
writer with any number of readers is fine. Use payload mode when training happens in one place
— a cron job, a console command, an admin page.

**Per-token mode is multi-writer.** With `setMode('token')` on `SqlStorage` or
`RedisStorage`, every training write is an atomic increment in the store — `cnt = cnt
+ delta` in SQL, `HINCRBY` inside a Lua script in Redis — and the model's totals are derived by
the store from what it holds rather than written from any process's snapshot. Any number of web
requests and background workers may train one model at once without losing a count; the test
suite proves it with parallel processes against SQLite, MySQL, PostgreSQL and Redis, for every
classifier variant — including the vocabulary-wide histograms Bernoulli and Complement score
from. This is the mode to use when training happens from concurrent requests.

A model becomes per-token when it is first saved. **Load it before training it further**: a new
classifier that is trained and saved without `load()` holds only its own documents, and `save()`
puts that model in place of the stored one, in this mode as in the other.

```php
$classifier->load('comment-spam');          // not needed before the very first save
$classifier->trainOne('spam', $comment);    // is in the store already; no save()
```

`save()` on a loaded per-token model stores its settings — alpha, tokenizer, calibration — and
leaves the counts to the training writes, which in turn leave the settings alone. So a console
command can calibrate a model while web requests train it. Saving it under another name or to
another storage throws, because that would mean reading the whole vocabulary.

Two things follow for a process holding a per-token model:

- Its resident scalars (document total, vocabulary size, category totals) are a snapshot. They
  are re-read from the store at the first use after a `trainOne()` on that process, and
  `LazyVocabulary::refresh()` re-reads them on demand; between those points another
  process may have moved them. Scores use the snapshot; the per-token statistics are always read
  live.
- The prefetched token batch is bounded by `MaxBatchTokens` (default 50,000) so a worker that
  scores documents indefinitely holds a bounded amount of memory.

Deltas are increments in both directions: `untrainOne()` sends negative ones. Every count is
clamped at zero, a category's total goes down by what its tokens really held, and a token that no document contains any more after a withdrawal leaves the
vocabulary (its vocabulary row is dropped in SQL, its hash and set membership in Redis), so a
model that trained and then untrained a document ends as it would have without it.

### Incremental training and the variants

Every classifier trains incrementally against a per-token model: `NaiveBayesClassifier`,
`MultinomialNaiveBayes`, `BernoulliNaiveBayes` and `ComplementNaiveBayes` alike, from any
number of processes at once, and a storage-backed model scores exactly — bit for bit — as a
resident model trained on the same documents.

Bernoulli and Complement need more than the document's own tokens: each keeps a per-category
aggregate that is a sum over the whole vocabulary (Bernoulli's absent-token mass, Complement's
weight norm), which a storage-backed vocabulary cannot walk. They do not have to. Each term of
those sums depends on a token only through a small integer — how many of the category's
documents contain it, how often it occurs outside the category — so the sum over tokens is a sum
over the distinct integers, weighted by how many tokens share each one. Those weights are the
`TokenHistogram` histograms, and a storage implementing `HistogramStorageInterface`
(both `SqlStorage` and `RedisStorage`) keeps them:

- The classifier names the families it needs in the model's metadata (`histograms`: `["d"]` for
  Bernoulli, `["g","a","k"]` for Complement, none for the multinomial classifiers, whose training
  writes therefore pay for none).
- `saveTokenModel()` writes them; `applyDeltas()` moves them in the same atomic unit as the
  counts. The cells the document's tokens counted towards lose one each, the cells they count
  towards afterwards gain one. The cost is proportional to the document.
- A loaded classifier reads them with the model (one small read) and again after each of its own
  training writes. They are integers and do not depend on alpha.

SQL keeps them in the `<Table>_hist` table. Bernoulli's histogram depends only on the row a
training write already locks, so it moves with no further locking and a Bernoulli model is
written as concurrently as a multinomial one. Complement's depends on a token's counts in every
category, so a write to a Complement model first locks the model's row in `<Table>_counters` and
those writes run one after another (each is a handful of statements); different models never
wait for each other. With `setAutoCreateTable(false)`, create the table from
`getCreateTokenTableSql()`. Redis keeps them in the `<KeyPrefix><name>:__hist` hash and moves
them inside the same Lua script that moves the token's counts.

#### Histogram modes (SQL, Complement)

The per-model lock is the price of histograms that are exact after every write. When a
Complement model is trained from many processes and a slightly stale score is acceptable,
`setHistogramMode()` on `SqlStorage` trades freshness for concurrency:

| `HistogramMode` | A training write | The histograms | Writers to one model |
| --- | --- | --- | --- |
| `immediate` (default) | moves them, under the model lock | exact after every write | one after another |
| `deferred` | journals the tokens it touched (`<Table>_journal`) | trail training until a worker folds the journal; exact once it is empty | side by side |
| `periodic` | does nothing extra | trail training until the next scheduled recount | side by side, at the cost of a multinomial write |

Both relaxed modes are served by one call, `maintainTokenHistograms($name)`: it folds a deferred
model's journal until it is empty and recounts a periodic model. Run it from **one** worker — a
cron job, a queue consumer, a loop in a console command:

```php
foreach (['comments', 'submissions'] as $model) {
    $storage->maintainTokenHistograms($model);    // returns the tokens folded / cells written
}
```

A fold costs in proportion to the tokens written since the last one and holds their rows only
for one small transaction (`foldTokenHistograms($name, $limit)` folds one batch), so a deferred
worker can run every few seconds or continuously. A recount costs in proportion to the model
and runs inside the database, so a periodic worker suits minutes or hours. Two workers at once
are safe — they take turns on the model's fold lock — just pointless. `getPendingTokenCount()`
reports the journal's length, which is the thing to monitor.

Between maintenance runs a Complement model scores with the histograms of the last run and the
counts of now, which shifts its weight norms slightly; rankings of clearly different documents
are unaffected, and scores are exact again after the next run. Do not use a relaxed mode where
every score must reflect every write the instant it lands.

The mode belongs to the model, not to the writer: it is recorded in the model's metadata
(`histogramMode`) when the model is saved through a storage configured with it, and from then on
every process follows the model whatever its own mode says. Change an existing model
with `setTokenHistogramMode($name, $mode)`, which recounts on the way; do it while training is
paused, since a writer caught mid-switch may have its histogram change missed until the next
`maintainTokenHistograms()`, which notices and recounts. Bernoulli and the multinomial
classifiers ignore the mode: they have no lock to avoid. The deferred mode keeps a copy of the
token statistics as last folded (`<Table>_folded`), so a deferred Complement model takes roughly
twice the rows of an immediate one. Redis has no modes; its writes are atomic scripts already.

A per-token Bernoulli or Complement model stored before histograms existed has none. They are
built in the store the first time such a model is loaded or trained — grouped queries in SQL, one
Lua script in Redis — and recorded in the metadata. That rebuild is the one step proportional to
the model: on Redis it blocks the server while it walks the model's tokens, so migrate a large
model off-peak by calling
`rebuildTokenHistograms($name, $families)` yourself. The same call repairs a model whose rows
were edited by hand.

A third-party `TokenStorageInterface` that does not implement `HistogramStorageInterface` still
serves Bernoulli and Complement models saved from a resident vocabulary (the aggregates travel in
the metadata), but training one incrementally clears them, and the next `classify()` raises
`bayesian_classifier_aggregate_missing` rather than score with a stale constant.

## What the classifier stores

`save()` on a classifier writes the payload built by `exportState()`:

| Key | Purpose |
| --- | --- |
| `kind` | The classifier variant marker; loading into a different variant throws `bayesian_classifier_kind_mismatch` |
| `name` | The model name |
| `alpha`, `useTfidf`, `spamCategory` | The configuration that affects the math |
| tokenizer name + settings | So a reloaded model tokenizes exactly as it was trained |
| per-category statistics | Document counts, token counts, per-token document counts, totals |
| document frequency map | Corpus-wide, for TF-IDF and for the out-of-vocabulary check |
| `calibration` | The fitted `TemperatureScaling`, when the model has been calibrated |
| `extra` | State other classes keep with the model, e.g. a tagger's per-label calibrations |
| `formatVersion` | The payload format (currently 2) |

Because the tokenizer travels with the model, a classifier trained with an n-gram tokenizer or a
chain tokenizes identically after `load()` into a fresh instance.

## Model size and memory

**In `payload` mode, a backend loads the whole model.** The payload is stored as a single unit —
one file, one row, one Redis key — and `load()` decodes all of it into PHP arrays before the
first classification. The figures here are for that mode; it is the right choice whenever the
model fits comfortably in a request, and the only mode the in-process and file backends offer.

The SQL and Redis backends also offer **token mode** (below), where a classification reads
only the document's own tokens, so a loaded model costs kilobytes regardless of size. That is a
different trade — one indexed query per classification instead of a one-time decode — covered
after the sizing here, which is what a resident model costs.

Measured with `composer benchmark` (`tests/benchmark/benchmark-storage.php`) on an Apple M-series
laptop, PHP 8.2, SQLite for the per-token layout, two categories that have both seen the whole
vocabulary. Rerun it on your own hardware; the ratios matter more than the milliseconds.

| Vocabulary | JSON payload | Decoded in PHP | Payload `load()` | Per-token `load()` | Payload `trainOne()`+`save()` | Per-token `trainOne()` |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 0.7 MB | 2.3 MB | 10 ms, 2.3 MB | 0.7 ms, 0.1 MB | 2 ms | 1 ms |
| 20,000 | 2.8 MB | 9.7 MB | 39 ms, 9.7 MB | 0.2 ms, < 0.1 MB | 5 ms | 1 ms |
| 100,000 | 14.0 MB | 43.7 MB | 195 ms, 43.7 MB | 0.3 ms, < 0.1 MB | 26 ms | 1 ms |

The payload runs **30–40 bytes per token-per-category**: each category keeps its own occurrence
and document counts for every token it has seen, plus one corpus-wide document-frequency map.
The decoded PHP structure is **3–4× the JSON**, because hash-table entries cost far more than
text. Budget both at once — `json_decode()` holds the string and the growing array
simultaneously. Ten categories over the same words cost roughly five times the model of two.

The per-token columns are what token mode buys: loading a model costs a metadata read and a
category read whatever its size, and training one document writes that document's rows instead
of re-serializing the model — about 18× faster at 100,000 tokens, and independent of the
vocabulary. Each classification then costs one indexed query for the document's tokens.

So size scales with vocabulary **times** categories. The effective lever is the feature space,
not the backend: raise the minimum length, supply stop words, or prefer word tokens over character
n-grams, which produce far more distinct features.

| Backend | Ceiling on one model | What usually binds first |
|---|---|---|
| `MemoryStorage` | PHP `memory_limit` | The limit itself; the model is also gone at end of process |
| `FileStorage` | Filesystem | PHP memory — one `.json` per model, read whole via `file_get_contents()` |
| `SqlStorage` | `LONGTEXT` 4 GB (MySQL), `TEXT` ~1 GB (PostgreSQL/SQLite) | MySQL `max_allowed_packet`, 64 MB by default |
| `RedisStorage` | 512 MB per string value (payload), or the Redis instance's RAM (token) | PHP memory in payload mode; the Redis instance in token mode |

In practice PHP's `memory_limit` binds long before any backend ceiling: a 64 MB payload needs
roughly 200–250 MB of PHP memory to decode and hold. A model too large for one process is a
signal to shrink the feature space, not to change backend.

## Choosing a backend

| Backend | Survives the request? | Shared across processes? | Needs |
| --- | --- | --- | --- |
| `MemoryStorage` | No | No | — |
| `FileStorage` | Yes | Same host only | A writable directory |
| `SqlStorage` | Yes | Yes | `ext-pdo` |
| `RedisStorage` | Yes | Yes | `ext-redis` |

All four live in `Belisoful\Bayesian\Storage`.

Using the SQL or Redis backend without its extension throws a `ConfigurationException`
(`bayesian_storage_pdo_missing` / `bayesian_storage_redis_missing`) — there is deliberately no
silent fallback to a backend that would quietly lose your models.

### `MemoryStorage`

Process-local, no I/O. Right for unit tests,
request-scoped classifiers, and any short-lived classification. Models are lost when the process
exits.

### `FileStorage`

JSON files in a directory, one per model. Good for development, small models, and single-host
deployments.

```php
$storage->setDirectory('/var/lib/myapp/bayesian');
```

Writes are **atomic**: the payload goes to a per-call unique temp file in the same directory
with `LOCK_EX`, then `rename()`s into place. `rename()` is atomic within a filesystem, so a
reader never sees a partial file and two concurrent saves of the same model cannot interleave
— but each save still replaces the whole model, so this is a single-writer backend (see
[Concurrency](#concurrency)). The directory is created on demand; an unset or empty directory
throws `bayesian_storage_directory_required`, and one that cannot be created or written throws
`bayesian_storage_directory_unwritable`.

Files are created with `setFileMode()` (default `0644`) and a created directory with
`setDirectoryMode()` (default `0755`); both accept an integer or an octal string. A
model file holds the tokens of its training data, so tighten them (`setFileMode('0600')`) when other
accounts on the host must not read it.

Model names are validated: a name containing a path separator or a null byte is rejected
(`bayesian_storage_name_invalid`) rather than resolved, so a name like `../../etc/passwd` cannot
escape the directory, and a name starting with a dot is rejected because a dotfile would be
saved but never listed.

### `SqlStorage`

SQLite, MySQL/MariaDB, or PostgreSQL through a `ConnectionInterface`. The library's own
implementation, `PdoConnection`, takes a DSN, which it opens at the first statement, or a PDO you
already have; a bare `PDO` given to the storage is wrapped in one.

```php
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;

$storage = new SqlStorage(new PdoConnection('mysql:host=localhost;dbname=app', 'user', 'secret'));
$storage = new SqlStorage($pdo);
```

Two things to know when the connection is one the application also uses:

- **Do not call the storage inside a transaction of your own.** A save or a training write runs
  in its own transaction and does not join yours; `begin()` fails and the exception names it.
- **The first use creates the tables**, and on MySQL a `CREATE TABLE` commits whatever is open.

Neither the DSN nor the password appears in a stack trace, a dump of the connection or a dump of a
classifier that uses it.

#### A connection of your own

A framework's connection fits behind the same interface, so its logging, profiling and
configuration see every statement. Seven methods, no SQL:

```php
interface ConnectionInterface
{
    public function getDriver(): string;                              // sqlite, mysql or pgsql
    public function execute(string $sql, array $parameters = []): int;
    public function query(string $sql, array $parameters = []): array;
    public function begin(): void;
    public function commit(): void;
    public function rollBack(): void;
    public function inTransaction(): bool;
}
```

The parameters are bound as strings, and `query()` returns rows keyed by the column names as the
statement spells them, in lower case. A failed statement throws, and the message of the exception
or of one before it in the chain must hold the driver's `SQLSTATE[...]`: that is how the storage
recognizes a deadlock and runs the transaction again. `inTransaction()` stays true after a commit
the database refused and is false once one took effect, even if something after it threw; that is
how the storage knows whether repeating the work would count it twice.

#### The table

The table (`bayesian_models` by default) is created on first use with driver-aware DDL —
`VARBINARY(764)` key and `LONGTEXT` payload on MySQL, `TEXT` on SQLite and PostgreSQL, 64-bit
`updated_at` everywhere. MySQL cannot index a `TEXT` column without a prefix length and caps
`TEXT` at 64 KB, which is why the key and payload types differ there. The key is binary, 191
characters of up to four bytes, because MySQL compares text by its collation, and to the default one
`resume` and `résumé` are the same word.

Tables that `prado-bayesian` created on MySQL have `VARCHAR(191)` keys. They go on working as they
did, words that differ only in case or accents sharing a row. To make them exact, stop training,
back the tables up and run once:

```php
$charset = 'utf8mb4';       // what the application connects with
foreach ($storage->getUpgradeTableSql('mysql', true, $charset) as $sql) {   // false without per-token tables
    $storage->getConnection()->execute($sql);
}
```

The third argument is the character set the **application's connection** uses, whatever the tables
have: `SELECT @@character_set_client` on that connection names it. It is `utf8mb4` unless the DSN or
the framework says otherwise. With the wrong one, models whose names, categories or words are not
plain ASCII are no longer found. Keep MySQL's strict mode on, which is the default: a word that does not
fit the character set then stops the upgrade with that table unchanged, instead of being damaged.

Every row is kept. Counts already merged stay merged; retrain the model where that matters.

Call `setAutoCreateTable(false)` when migrations own the schema or the database user has no DDL
rights. The DDL runs at most once per connection, because it forces an implicit commit on MySQL.

The upsert is driver-aware too: `ON DUPLICATE KEY UPDATE` on MySQL, `ON CONFLICT … DO UPDATE`
on SQLite and PostgreSQL.

Without a connection the storage raises `bayesian_storage_connection_required` rather than
inventing a database: a trained model is not scratch data.

The table name is interpolated into the SQL — an identifier cannot be a bound parameter — so it is
validated against `[A-Za-z_][A-Za-z0-9_]*` and at most 48 characters (the per-token tables add
suffixes, and PostgreSQL and MySQL cap identifiers at 63/64) and throws
`bayesian_storage_table_invalid` otherwise, which keeps it from becoming an injection vector.

#### Per-token mode

In token mode the storage uses eight tables: `<table>` for the metadata row,
`<table>_tokens` (one row per model, token and category), `<table>_categories`,
`<table>_vocab` (one row per distinct token of a model), `<table>_counters`, `<table>_hist`
(the token histograms of Bernoulli and Complement models; see
[Incremental training and the variants](#incremental-training-and-the-variants)), and
`<table>_journal` and `<table>_folded`, used only by models in the deferred
[histogram mode](#histogram-modes-sql-complement). They are
created on first use like the main table; with `setAutoCreateTable(false)`, take the DDL from
`getCreateTokenTableSql($driver)`. Training is a set of atomic upserts inside one transaction,
so many processes may train at once ([Concurrency](#concurrency)). Every write takes its locks in
one order — a token's `<table>_vocab` row first (shared by writes that add documents, exclusive
for writes that withdraw them, since whether a token leaves the vocabulary depends on its rows in
every category), then the token rows in sorted order — so writers queue rather than deadlock, and
a write the database still picks as a deadlock victim is retried, which is safe because it is
made of increments.

Token columns hold 191 characters on MySQL and PostgreSQL. A token longer than that, one that is
not valid UTF-8, and on PostgreSQL one with a null byte is stored under a fixed-width surrogate key (its
first 150 characters, a `~`, and 40 hex digits of its SHA-1) on every driver, so a URL from a
regex tokenizer or a run of characters trains and scores like any other token; the encoding is
invisible to callers. Model and category names are limited to 191 characters by the same
columns, and must be UTF-8 without null bytes; others are refused
(`bayesian_storage_name_invalid`, `bayesian_category_invalid`).

The metadata row of a per-token model carries a `layoutVersion` (currently `2`). A model written
by `prado-bayesian` 0.1.0 (layout 1, which kept the totals in the metadata and had no vocabulary or counters
tables) is upgraded in place, inside one transaction, the first time it is read — the tables
layout 1 lacked (`<table>_vocab`, `<table>_counters`, `<table>_hist`, `<table>_journal` and
`<table>_folded`) are created automatically unless `setAutoCreateTable(false)`; with it off, create all
five from `getCreateTokenTableSql($driver)` before the first read. A
layout newer than the installed release is refused with `bayesian_storage_layout_unsupported`.

### `RedisStorage`

One Redis key per model, plus a Redis set holding the index of model names (which is what
`list()` reads). Right for shared hosting and for multiple application servers that should see
the same trained model.

```php
$storage = new RedisStorage();
$storage->setHost('127.0.0.1');
$storage->setKeyPrefix('bayesian:');
```

Each of `Host`, `Port`, `Timeout`, `Password`, `Database`, `KeyPrefix` and `IndexKey` has a
setter. Or inject a fully configured client with `setRedis()`.

The connection opens lazily on the first save or load, and the result of every command is checked:
a failed `AUTH`, a refused write and a refused read raise rather than being mistaken for success or
for a model that does not exist (`bayesian_storage_redis_connect_failed`,
`bayesian_storage_redis_write_failed`, `bayesian_storage_redis_read_failed`).

A client given to `setRedis()` must not be inside a transaction or pipeline when the storage uses
it. Token mode also refuses one with a key prefix, a serializer or compression
(`bayesian_storage_redis_client_unsupported`): its scripts build keys and read values on the server,
where the client's options do not reach. Use `KeyPrefix` instead, or give the storage a client of
its own.

Unlike the file backend, a path separator in a model name is harmless here. A name is rejected
when it is empty, contains a null byte, contains the sequence `:__`, which the per-token
sub-keys start with (a model named `m:__t:x` would share a key with token `x` of model `m`), or
would take the key of the index: with the prefix above and the default `IndexKey`,
`bayesian:models`, a model cannot be named `models`.
Two applications sharing one Redis must set both `KeyPrefix` and `IndexKey`: the index of model
names is a key of its own and does not follow the prefix.

Like the SQL backend, it can also store a model **per token** (`setMode('token')`): a metadata
string, two category hashes, a token set, one hash per token, and for Bernoulli and Complement
models a histogram hash, with the document's tokens
read back in a single pipelined round trip. Training is one Lua script applying
`HINCRBY` increments, so a document's counts land atomically and any number of processes may
train at once ([Concurrency](#concurrency)); the vocabulary size is the cardinality of the token
set and the document total the sum of the category counts, so neither can drift. Deleting a
per-token model is one script too, so a trainer racing the delete cannot leave orphan keys. The
scripts touch keys derived from the model name, which a Redis Cluster does not allow: use a
single instance or Sentinel-managed replicas.

The metadata carries a `layoutVersion` (currently `2`); a model written by `prado-bayesian` 0.1.0 is upgraded in
place on first read, and a newer layout is refused with `bayesian_storage_layout_unsupported`.

The important caveat is that per-token mode raises the *per-process* ceiling, not the
machine's — Redis still holds the whole model in RAM. It solves the cost of loading a large
model into every PHP request and the `memory_limit` wall; it does not give disk-bound models the
way SQL does.

## Converting a model to per-token

A model trained and saved in `payload` mode can be moved to a per-token backend without
retraining, with `ModelConverter`. It loads the whole-payload model into a resident
vocabulary and re-saves it in the destination's per-token layout, reading the classifier variant
from the model's stored `kind` so a caller need not know which variant each model is.

```php
use Belisoful\Bayesian\ModelConverter;

$converter = new ModelConverter();
$converter->convert($fileStorage, $sqlTokenStorage, 'comment-spam');   // one model
$converter->convertAll($fileStorage, $sqlTokenStorage);                // every model the source holds
```

To promote a model to per-token **within one database**, point a payload-mode and a token-mode
storage at the same connection and convert between them:

```php
$connection = new PdoConnection('sqlite:/var/lib/myapp/bayesian.db');
$payload = new SqlStorage($connection);
$token = new SqlStorage($connection);
$token->setMode('token');
$converter->convert($payload, $token, 'comment-spam');
```

The conversion is exact — the per-token model scores identically to the payload one. Only this
direction is supported: per-token to payload would mean enumerating the whole vocabulary, which
the per-token layout deliberately does not expose. Keep the payload copy, or retrain, if you need
to go back.

## Models saved by prado-bayesian

`prado-bayesian` 0.1 and 0.2 held these algorithms before this library did. Their models load
here from every backend, and the test suite compares the scores with those the releases computed:
the same to the last bit for 0.2 (on Windows, whose `log()` rounds differently, within 1e-14),
and within 1e-12 for 0.1.

What changed is how a tokenizer is named. Those releases wrote its PHP class name; this library
writes `word`, `ngram`, `regex` or `chain`, so a saved model depends on no class name but that of
a tokenizer of your own. Both are read. The older releases read only their own, and refuse a model
saved in the new format, so **upgrade every process that shares a store before one of them saves**.

## Writing your own

Implement `StorageInterface` and honor the contract above — most importantly `load()` returning
`null` for both "unknown" and "unparseable", and `list()` returning the names as strings in byte
order. A per-token storage implements `TokenStorageInterface`, whose `applyDeltas()` writes one document
under all its categories in one atomic step. Nothing else in
the library needs to know the backend exists:

```php
$classifier->setStorage(new MyStorage());
$classifier->setName('comment-spam');
$classifier->save();
```
