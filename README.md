# PHP Bayesian

Bayesian text classification for PHP 8.2 and later, with no runtime dependencies beyond
`ext-mbstring`: spam filtering, tagging, recommendation, and models that many processes can train
at once.

- **Classifiers**: multinomial, Bernoulli and complement Naive Bayes, trained one document at a
  time, with an exact inverse (`untrainOne()`) for each training call.
- **Tokenizers**: words with stop words, character or word n-grams, regular expressions, chains of
  them, or your own.
- **Tagging and recommendation** on top of any of the classifiers.
- **Calibration** of scores into probabilities, and the metrics to judge a model.
- **Storage** in memory, files, SQLite, MySQL/MariaDB, PostgreSQL or Redis. SQL and Redis can keep
  a model per token, so it costs a request kilobytes whatever its size, and any number of
  processes train it without losing a count.

For the PRADO framework, use [prado-bayesian](https://github.com/belisoful/prado-bayesian).

## Install

```sh
composer require belisoful/php-bayesian
```

SQL storage needs `ext-pdo` and the driver of the database; Redis storage needs `ext-redis`.

## Spam filter

```php
use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Storage\FileStorage;

$storage = new FileStorage();
$storage->setDirectory('/var/lib/myapp/bayesian');

$classifier = new NaiveBayesClassifier();
$classifier->setStorage($storage);
$classifier->setName('comments');
$classifier->trainOne('spam', 'Buy cheap watches now!!!');
$classifier->trainOne('spam', 'Limited time offer, click here');
$classifier->trainOne('ham', 'Are we still meeting for lunch tomorrow?');
$classifier->trainOne('ham', 'I attached the report you asked for');
$classifier->save();

// On a later request:
$classifier = new NaiveBayesClassifier();
$classifier->setStorage($storage);
$classifier->load('comments');
$classifier->classify('cheap offer');   // 'spam'
$classifier->isSpam('cheap offer');     // true
$classifier->score('cheap offer');      // ['spam' => 0.95…, 'ham' => 0.04…]
```

A model saves its tokenizer, smoothing and calibration, so a loaded one behaves as the saved one
did. `score()` ranks; it returns probabilities once the model is
[calibrated](docs/concepts.md#calibration).

[`examples/spam-filter.php`](examples/spam-filter.php) is this as a script.

## A model in a database

```php
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;

$storage = new SqlStorage(new PdoConnection('mysql:host=localhost;dbname=app', 'user', 'secret'));
$storage->setMode(SqlStorage::MODE_TOKEN);
```

`new SqlStorage($pdo)` takes a PDO you already have, and
[`ConnectionInterface`](docs/storage.md#a-connection-of-your-own) puts a framework's own
connection behind it. The tables are created on first use.

In token mode each word is a row and training is an atomic increment, so web requests and
workers can train one model together. In the default payload mode the model is one row and the
last save wins. [Storage](docs/storage.md) compares them.

## Documents from outsiders

The author of a document chooses its size and its words, so both have limits: 1 MiB of text
(`setMaxDocumentBytes()`) and 10,000 different words (`setMaxDocumentTokens()`). A larger one throws
`bayesian_document_too_large`; `0` lifts a limit. [Limits](docs/concepts.md#limits-on-a-document)
says what they protect, and when
to lower the first: character n-grams of 1 MiB need more than PHP's usual 128 MB of memory.

## Tags

```php
use Belisoful\Bayesian\Tagger;

$tagger = new Tagger();
$tagger->train(['php', 'security'], 'Validate every request parameter before it reaches the SQL query');
$tagger->train(['cooking'], 'Simmer the sauce for twenty minutes');
$tagger->train([], 'The meeting moved to Tuesday');     // an example of none of them

$tagger->probabilities('Escape the query parameters');  // one for every label
$tagger->tag('Escape the query parameters');            // those over the threshold, highest first
```

## Recommendations

```php
use Belisoful\Bayesian\Recommender;

$recommender = new Recommender();
$recommender->setPositiveCategory('liked');
$classifier = $recommender->getClassifier();
foreach (['red shoes', 'blue sneakers', 'leather boots'] as $item) {
    $classifier->trainOne('liked', $item);
}
foreach (['red hat', 'blue scarf', 'leather belt'] as $item) {
    $classifier->trainOne('ignored', $item);
}
$recommender->recommend(['red shoes', 'leather belt'], ['red sneakers', 'red hat']);
// ['red sneakers' => 0.83…, 'red hat' => 0.17…]
```

## Errors

Every exception implements `Exception\BayesianException` and has a stable `getErrorCode()`, such
as `bayesian_classifier_not_trained`. Each also extends the SPL exception that fits:

| Exception | Extends | When |
|---|---|---|
| `InvalidValueException` | `InvalidArgumentException` | A value, a document or a saved model that cannot be used |
| `InvalidOperationException` | `LogicException` | A call that does not fit the object's state |
| `ConfigurationException` | `RuntimeException` | A missing name, storage, extension or server |
| `StorageException` | `RuntimeException` | A read or write that failed |

## More

- [Concepts](docs/concepts.md): the event models, smoothing, TF-IDF, calibration, evaluation
- [Storage](docs/storage.md): the backends, concurrency, model sizes, converting, writing your own
- [Models saved by prado-bayesian](docs/storage.md#models-saved-by-prado-bayesian) load here
  and score the same

## Development

```sh
composer fulltest    # lint, code style, PHPStan, tests
composer benchmark   # the figures in docs/storage.md
```

Tests that need MySQL, PostgreSQL or Redis skip without them; `tests/Support/Backends.php` lists
the environment variables that name them.

## License

[BSD-3-Clause](LICENSE)
