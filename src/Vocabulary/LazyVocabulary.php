<?php

/**
 * LazyVocabulary class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Vocabulary;

use Belisoful\Bayesian\Exception\InvalidOperationException;
use Belisoful\Bayesian\Payload;
use Belisoful\Bayesian\Storage\HistogramStorageInterface;
use Belisoful\Bayesian\Storage\TokenStorageInterface;
use Belisoful\Bayesian\TokenHistogram;

/**
 * LazyVocabulary class.
 *
 * A vocabulary that keeps its scalars and categories resident and reads per-token statistics
 * from an {@see TokenStorageInterface} on demand.  It is what lets a model outgrow the process
 * that classifies against it: a 100,000-token model costs tens of megabytes as a
 * {@see Vocabulary} and a single indexed query here.
 *
 * The read pattern is a batch, not a stream.  {@see prefetch()} issues one call for every token
 * of the document about to be scored and holds the result for the scoring pass; the per-token
 * accessors then answer from that batch without touching storage.  Scoring without prefetching
 * still produces correct scores, but every unfetched token reads as out-of-vocabulary — so the
 * classifiers call it, and anything else reading a token directly should too.
 *
 * What this class will not do is pretend to a completeness it does not have.  There is no way
 * to enumerate the vocabulary, so {@see getDocumentFrequency()} throws rather than returning
 * the prefetched slice and {@see getSupportsFullScan()} answers false.  The classifier
 * aggregates that sum over the whole vocabulary — Bernoulli's absent-token mass, Complement's
 * weight norms — are computed from the {@see TokenHistogram} histograms the storage
 * keeps ({@see getTokenHistograms()}), which a training write moves along with the counts.  A
 * caller that needs the whole model should load it into a {@see Vocabulary} instead.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class LazyVocabulary implements VocabularyInterface
{
	/** @var TokenStorageInterface The backend serving the per-token statistics. */
	private TokenStorageInterface $storage;

	/** @var string The model name to read under. */
	private string $model;

	/** @var array<string, LazyCategory> The categories, keyed by name. */
	private array $categories = [];

	/** @var int The total number of training documents. */
	private int $totalDocuments = 0;

	/** @var int The number of distinct tokens in the corpus, from the stored metadata. */
	private int $vocabularySize = 0;

	/** @var int The corpus-wide token total, summed from the category scalars. */
	private int $globalTokenTotal = 0;

	/**
	 * @var array<string, array<string, array{count:int, docCount:int}>> The last prefetched
	 * batch, keyed by token then category.
	 */
	private array $batch = [];

	/** @var array<string, bool> The tokens the current batch covers, whether or not they exist, by {@see fetchedKey()}. */
	private array $fetched = [];

	/** @var ?int The secret of {@see fetchedKey()}. */
	private ?int $seed = null;

	/** @var int Bumped whenever the model is re-read, for {@see getStateSignature()}. */
	private int $generation = 0;

	/** @var array<string, mixed> The model metadata as last read from storage. */
	private array $meta = [];

	/** @var bool Whether a write made through this object has not been read back yet. */
	private bool $stale = false;

	/**
	 * @var array<string, array<string, array<string, array<int, int>>>> The histograms read for
	 * the current generation, keyed by the family list they were read for.
	 */
	private array $histograms = [];

	/** @var int The most tokens the batch holds before it is started afresh. */
	private int $maxBatchTokens = self::DEFAULT_MAX_BATCH_TOKENS;

	/**
	 * The default cap on the prefetched batch, in tokens.  The batch is cumulative so that one
	 * document scored against several classifiers costs one read; without a cap a worker that
	 * scores documents for hours would hold every token it ever read.
	 */
	public const DEFAULT_MAX_BATCH_TOKENS = 50000;

	/**
	 * Binds a vocabulary to a model in a per-token backend.
	 * @param TokenStorageInterface $storage The backend.
	 * @param string $model The model name.
	 */
	public function __construct(TokenStorageInterface $storage, string $model)
	{
		$this->storage = $storage;
		$this->model = $model;
	}

	/**
	 * Loads the model's scalars and categories, leaving the per-token statistics in storage.
	 * @param array<string, mixed> $meta The model metadata.
	 * @param array<string, array{documentCount:int, totalTokens:int}> $categories The scalars.
	 * @throws \Belisoful\Bayesian\Exception\InvalidValueException When a number cannot be a count.
	 */
	public function initialize(array $meta, array $categories): void
	{
		$this->meta = $meta;
		$this->stale = false;
		$this->totalDocuments = Payload::count($meta['totalDocuments'] ?? null, $this->model, 'document total');
		$this->vocabularySize = Payload::count($meta['vocabularySize'] ?? null, $this->model, 'vocabulary size');
		$this->categories = [];
		$this->globalTokenTotal = 0;
		// Restore the training order the model was saved with; anything the metadata does not
		// name (a category added by a writer that did not update it) follows, so a category can
		// never be dropped by an out-of-date order list.
		$ordered = [];
		foreach (Payload::stringList($meta['categoryOrder'] ?? null) as $name) {
			if (isset($categories[$name])) {
				$ordered[$name] = $categories[$name];
			}
		}
		foreach ($categories as $name => $stats) {
			$ordered[(string) $name] = $stats;
		}
		$categories = $ordered;
		foreach ($categories as $name => $stats) {
			$documentCount = Payload::count($stats['documentCount'], $this->model, 'document counts');
			$totalTokens = Payload::count($stats['totalTokens'], $this->model, 'token totals');
			if ($documentCount <= 0) {
				// A category every document has been withdrawn from is not a category, whatever
				// row the storage keeps for it.
				continue;
			}
			$this->categories[(string) $name] = new LazyCategory((string) $name, $this, $documentCount, $totalTokens);
			$this->globalTokenTotal += $totalTokens;
		}
		$this->batch = [];
		$this->fetched = [];
		$this->histograms = [];
		$this->generation++;
	}

	/**
	 * Re-reads the model's scalars and categories from storage, replacing this process's copy.
	 *
	 * Happens by itself before the first read after a training write, because the storage is the
	 * only party that knows what other writers have done in the meantime; the resident numbers
	 * are a snapshot, never the truth.  Also useful to a long-lived worker that wants to see training done elsewhere
	 * without reloading the classifier.
	 */
	public function refresh(): void
	{
		$this->initialize($this->storage->loadTokenMeta($this->model) ?? [], $this->storage->loadTokenCategories($this->model));
	}

	/**
	 * Re-reads the model when this object has written to it since the last read.  The write
	 * itself does not: the document is stored by then, and a failure to read would look like a
	 * failure to train, which a caller answers by training the document a second time.
	 */
	private function synchronize(): void
	{
		if ($this->stale) {
			$this->refresh();
		}
	}

	/**
	 * Returns whether this vocabulary reads the given model of the given storage.
	 * @param TokenStorageInterface $storage The storage.
	 * @param string $model The model name.
	 * @return bool Whether it does.
	 */
	public function getIsStoredIn(TokenStorageInterface $storage, string $model): bool
	{
		return $this->storage === $storage && $this->model === $model;
	}

	/**
	 * Returns whether the storage behind this vocabulary keeps token histograms.
	 * @return bool Whether {@see getTokenHistograms()} can answer.
	 */
	public function getSupportsTokenHistograms(): bool
	{
		return $this->storage instanceof HistogramStorageInterface;
	}

	/**
	 * Returns the model's token histograms of the given families, read from the storage once
	 * per loaded state — they are re-read after {@see refresh()}, and so after every training
	 * write made through this vocabulary.
	 *
	 * A model whose metadata does not name the families yet (one stored before histograms
	 * existed) has them built in the store first, which is the one step here proportional to
	 * the model and happens once per model.
	 * @param string[] $families The family letters wanted.
	 * @return ?array<string, array<string, array<int, int>>> The histograms, as family =>
	 * category => value => token count; null when the storage keeps none.
	 */
	public function getTokenHistograms(array $families): ?array
	{
		$storage = $this->storage;
		if (!($storage instanceof HistogramStorageInterface)) {
			return null;
		}
		$this->synchronize();
		$families = TokenHistogram::families($families);
		$cacheKey = implode('', $families);
		if (!isset($this->histograms[$cacheKey])) {
			$kept = TokenHistogram::families($this->meta['histograms'] ?? null);
			if (array_diff($families, $kept) !== []) {
				$storage->rebuildTokenHistograms($this->model, $families);
				$this->meta['histograms'] = TokenHistogram::families(array_merge($kept, $families));
			}
			$this->histograms[$cacheKey] = $storage->loadTokenHistograms($this->model, $families);
		}
		return $this->histograms[$cacheKey];
	}

	/**
	 * Returns the model name this vocabulary reads under.
	 * @return string The model name.
	 */
	public function getModelName(): string
	{
		return $this->model;
	}

	/**
	 * Returns the most tokens the prefetched batch holds before it is started afresh.
	 * @return int The cap.
	 */
	public function getMaxBatchTokens(): int
	{
		return $this->maxBatchTokens;
	}

	/**
	 * Sets the most tokens the prefetched batch holds.  When a prefetch would push the batch
	 * past it, the batch is dropped and started from the document being fetched, so a process
	 * that scores documents indefinitely holds a bounded number of tokens.  A document longer
	 * than the cap is still fetched whole.  Values below 1 are treated as 1.
	 * @param int $value The cap, in tokens.
	 */
	public function setMaxBatchTokens(int $value): void
	{
		$this->maxBatchTokens = $value < 1 ? 1 : $value;
	}

	/**
	 * Returns a statistic of one token in one category from the current batch.  Used by
	 * {@see LazyCategory}; a token outside the batch reads as 0.
	 * @param string $category The category name.
	 * @param string $token The token.
	 * @param string $field Either `count` or `docCount`.
	 * @return int The statistic.
	 */
	public function getPrefetchedCount(string $category, string $token, string $field): int
	{
		$this->synchronize();
		return (int) ($this->batch[$token][$category][$field] ?? 0);
	}

	/**
	 * Fetches the statistics of the given tokens in one batched read.
	 *
	 * Tokens already covered by the current batch are not re-requested, so scoring the same
	 * document against several classifiers costs one query, not several.  The batch is
	 * cumulative within a model, bounded by {@see getMaxBatchTokens MaxBatchTokens}, and is
	 * dropped whenever {@see initialize()} re-reads the model.
	 * @param string[] $tokens The tokens about to be read.
	 */
	public function prefetch(array $tokens): void
	{
		$this->synchronize();
		$wanted = [];
		foreach ($tokens as $token) {
			$key = $this->fetchedKey((string) $token);
			if (!isset($this->fetched[$key])) {
				$wanted[$key] = (string) $token;
			}
		}
		if ($wanted === []) {
			return;
		}
		if (count($this->fetched) + count($wanted) > $this->maxBatchTokens && $this->fetched !== []) {
			// Start over from this document rather than growing without bound.
			$this->batch = [];
			$this->fetched = [];
			$wanted = [];
			foreach ($tokens as $token) {
				$wanted[$this->fetchedKey((string) $token)] = (string) $token;
			}
		}
		$rows = $this->storage->loadTokens($this->model, array_values($wanted));
		foreach ($rows as $token => $categories) {
			foreach ($categories as $stats) {
				Payload::count($stats['count'], $this->model, 'token counts');
				Payload::count($stats['docCount'], $this->model, 'token document counts');
			}
			$this->batch[(string) $token] = $categories;
		}
		// Record every token asked for, not only those that came back: a token with no row is
		// out of vocabulary, and remembering that keeps it from being re-queried.
		foreach ($wanted as $key => $_) {
			$this->fetched[$key] = true;
		}
	}

	/**
	 * Returns the key a token is remembered under in the batch.  It depends on a secret of the
	 * process, because the tokens come from outside and can be chosen to share PHP's own hash,
	 * and each document scored would then search through all of them.
	 * @param string $token The token.
	 * @return string The key.
	 */
	private function fetchedKey(string $token): string
	{
		$this->seed ??= random_int(1, PHP_INT_MAX);
		return 'k' . hash('xxh128', $token, true, ['seed' => $this->seed]);
	}

	/**
	 * Returns the named category, or null if it does not exist.
	 * @param string $name The category name.
	 * @return ?Category The category, or null.
	 */
	public function getCategory(string $name): ?Category
	{
		$this->synchronize();
		return $this->categories[$name] ?? null;
	}

	/**
	 * Returns the categories in the order they were loaded.
	 * @return Category[] The categories.
	 */
	public function getCategories(): array
	{
		$this->synchronize();
		return array_values($this->categories);
	}

	/**
	 * Returns the category names in the order they were loaded.
	 * @return string[] The category names.
	 */
	public function getCategoryNames(): array
	{
		$this->synchronize();
		return array_keys($this->categories);
	}

	/**
	 * Returns whether any category was loaded.
	 * @return bool Whether the vocabulary is empty.
	 */
	public function getIsEmpty(): bool
	{
		$this->synchronize();
		return $this->categories === [];
	}

	/**
	 * Returns the total number of training documents across all categories.
	 * @return int The total.
	 */
	public function getTotalDocuments(): int
	{
		$this->synchronize();
		return $this->totalDocuments;
	}

	/**
	 * Returns the number of distinct tokens in the corpus, from the stored metadata rather than
	 * by counting rows.
	 * @return int The vocabulary size.
	 */
	public function getVocabularySize(): int
	{
		$this->synchronize();
		return $this->vocabularySize;
	}

	/**
	 * Returns whether some training document contains the token, from the current batch.  A
	 * token whose rows all read zero — every document containing it was withdrawn — is not in
	 * the vocabulary, exactly as in the resident implementation.
	 * @param string $token The token.
	 * @return bool Whether the token is in the vocabulary.
	 */
	public function hasToken(string $token): bool
	{
		return $this->getTokenDocumentFrequency($token) > 0;
	}

	/**
	 * Returns the number of documents containing the token, across all categories.
	 *
	 * A training document belongs to exactly one category, so the corpus-wide document
	 * frequency is the sum of the per-category document counts already in the batch — it needs
	 * no separate stored value, and so cannot disagree with one.
	 * @param string $token The token.
	 * @return int The document frequency; 0 when the token is unknown.
	 */
	public function getTokenDocumentFrequency(string $token): int
	{
		$this->synchronize();
		$total = 0;
		foreach ($this->batch[$token] ?? [] as $stats) {
			$total += $stats['docCount'];
		}
		return $total;
	}

	/**
	 * Returns the total occurrences of the token across every category, summed from the batch.
	 * @param string $token The token.
	 * @return int The corpus-wide occurrence count.
	 */
	public function getTokenGlobalCount(string $token): int
	{
		$this->synchronize();
		$total = 0;
		foreach ($this->batch[$token] ?? [] as $stats) {
			$total += $stats['count'];
		}
		return $total;
	}

	/**
	 * Returns the corpus-wide token total, summed from the resident category scalars.
	 * @return int The corpus-wide token total.
	 */
	public function getGlobalTokenTotal(): int
	{
		$this->synchronize();
		return $this->globalTokenTotal;
	}

	/**
	 * Returns false: the vocabulary lives in storage and is not enumerable from here.
	 * @return bool Always false.
	 */
	public function getSupportsFullScan(): bool
	{
		return false;
	}

	/**
	 * Not available.  Returning the prefetched slice would answer "every token in the corpus"
	 * with a fraction of it, and nothing downstream could tell the difference.
	 * @throws InvalidOperationException Always.
	 * @return array<string, int> Never returns.
	 */
	public function getDocumentFrequency(): array
	{
		throw new InvalidOperationException('bayesian_vocabulary_full_scan_unavailable', $this->model);
	}

	/**
	 * Returns a cache key covering the loaded state.  The per-token statistics are not resident,
	 * so the signature tracks the model identity and the scalars that change when it is
	 * re-read or trained.
	 * @return string The signature.
	 */
	public function getStateSignature(): string
	{
		$this->synchronize();
		return 'lazy:' . $this->model . ':' . $this->generation . ':' . $this->totalDocuments
			. ':' . $this->vocabularySize . ':' . count($this->categories);
	}

	/**
	 * Not available: a storage-backed vocabulary is trained through
	 * {@see applyDocument()}, which writes the deltas out rather than accumulating them here.
	 * @param string $category The category name.
	 * @param string[] $tokens The document's tokens.
	 * @throws InvalidOperationException Always.
	 */
	public function addDocument(string $category, array $tokens): void
	{
		throw new InvalidOperationException('bayesian_vocabulary_readonly', $this->model);
	}

	/**
	 * Records one training document by writing its deltas to storage.
	 *
	 * Only the document's own tokens are written, so the cost is proportional to the document
	 * rather than to the model — the reason a per-token model can be trained incrementally at
	 * all, where a whole-payload model has to be re-serialized in full.  The storage applies
	 * the deltas as atomic increments and derives the model's totals itself, so any number of
	 * processes may train one model at once; the next read through this vocabulary re-reads
	 * those totals rather than trusting its own arithmetic, since another writer may have moved
	 * them too.
	 * @param string|string[] $category The category, or several the document is filed under
	 * at once.
	 * @param string[] $tokens The document's tokens, with multiplicity.
	 * @param array<string, mixed> $meta The model metadata, for a storage that has none yet.
	 */
	public function applyDocument(string|array $category, array $tokens, array $meta): void
	{
		$this->write($category, $tokens, $meta, 1);
	}

	/**
	 * Writes a document's deltas.
	 * @param string|string[] $category The category or categories.
	 * @param string[] $tokens The document's tokens, with multiplicity.
	 * @param array<string, mixed> $meta The model metadata.
	 * @param int $sign 1 to add the document, -1 to withdraw it.
	 */
	private function write(string|array $category, array $tokens, array $meta, int $sign): void
	{
		$deltas = [];
		foreach ($tokens as $token) {
			$token = (string) $token;
			$deltas[$token] ??= ['count' => 0, 'docCount' => $sign];
			$deltas[$token]['count'] += $sign;
		}
		// Before the write: whatever becomes of it, what is resident is out of date.
		$this->stale = true;
		$this->storage->applyDeltas($this->model, $category, $deltas, $meta, [
			'documentCount' => $sign,
			'totalTokens' => $sign * count($tokens),
		]);
	}

	/**
	 * Not available: a storage-backed vocabulary is untrained through
	 * {@see withdrawDocument()}, which writes the deltas out rather than applying them here.
	 * @param string $category The category name.
	 * @param string[] $tokens The document's tokens.
	 * @throws InvalidOperationException Always.
	 */
	public function removeDocument(string $category, array $tokens): void
	{
		throw new InvalidOperationException('bayesian_vocabulary_readonly', $this->model);
	}

	/**
	 * Withdraws one training document by writing its negative deltas to storage: the inverse of
	 * {@see applyDocument()}.  The storage takes away no more than it holds and drops a token
	 * from the vocabulary when no document contains it any more, so the model ends as it would
	 * have without the document.
	 * @param string|string[] $category The category, or several the document was filed under.
	 * @param string[] $tokens The document's tokens, with multiplicity.
	 * @param array<string, mixed> $meta The model metadata.
	 */
	public function withdrawDocument(string|array $category, array $tokens, array $meta): void
	{
		$this->write($category, $tokens, $meta, -1);
	}

	/**
	 * Not available: use {@see initialize()}, which takes the scalar form this class holds.
	 * @param Category[] $categories The categories.
	 * @param array<string, int> $documentFrequency The document frequencies.
	 * @param int $totalDocuments The total document count.
	 * @throws InvalidOperationException Always.
	 */
	public function setStats(array $categories, array $documentFrequency, int $totalDocuments): void
	{
		throw new InvalidOperationException('bayesian_vocabulary_readonly', $this->model);
	}
}
