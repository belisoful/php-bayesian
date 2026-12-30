<?php

/**
 * NaiveBayesClassifier class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Classifier;

use Belisoful\Bayesian\Calibration\TemperatureScaling;
use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidOperationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Math\BayesMath;
use Belisoful\Bayesian\Math\TfIdf;
use Belisoful\Bayesian\Payload;
use Belisoful\Bayesian\Storage\StorageInterface;
use Belisoful\Bayesian\Storage\TokenStorageInterface;
use Belisoful\Bayesian\TokenHistogram;
use Belisoful\Bayesian\Tokenizer\TokenizerFactory;
use Belisoful\Bayesian\Tokenizer\TokenizerInterface;
use Belisoful\Bayesian\Tokenizer\WordTokenizer;
use Belisoful\Bayesian\TrainingSet;
use Belisoful\Bayesian\Vocabulary\Category;
use Belisoful\Bayesian\Vocabulary\LazyVocabulary;
use Belisoful\Bayesian\Vocabulary\Vocabulary;
use Belisoful\Bayesian\Vocabulary\VocabularyInterface;

/**
 * NaiveBayesClassifier class.
 *
 * The canonical Naive Bayes text classifier, used here as the default spam filter and the
 * base for the recommender.  The implementation is the multinomial event model with
 * Laplace (add-one) smoothing and a {@see TfIdf} re-weighting knob:
 *
 *   P(category | document) ∝ P(category) · ∏ P(token | category)^{tfidf_weight(token, count)}
 *
 * Computations happen in log space ({@see BayesMath}) to avoid the underflow that bites
 * straight multiplication of thousands of small probabilities, then the relative log-scores
 * are normalized back to a distribution that sums to one.  Those are *not* calibrated
 * probabilities — Naive Bayes is overconfident by construction — until a
 * {@see TemperatureScaling} is fitted on held-out documents with {@see calibrate()} and
 * installed as the {@see setCalibration() Calibration}; {@see score()} then applies it, and
 * the fitted temperature is saved with the model.  {@see logScores()} always returns the raw
 * log-posteriors.
 *
 * The feature vocabulary is fixed by training: a token never seen in any category is
 * out-of-vocabulary and is skipped at classification time (the convention of scikit-learn
 * and Manning et al.).  Penalizing unseen tokens instead would push every novel document
 * toward the smallest category, because the smoothed penalty shrinks as the category grows.
 *
 * Category names are used as PHP array keys in {@see score()}, so a purely numeric name
 * such as `"2024"` comes back as the integer key `2024`; {@see classify()} always returns a
 * string.
 *
 * The classifier owns its {@see VocabularyInterface} and a configured {@see TokenizerInterface};
 * an optional {@see StorageInterface} persists the trained state under a name.  The same
 * classifier is reusable for any number of categories — train it once, classify forever.
 *
 * The {@see isSpam()} helper is a two-category shortcut assuming one category is "spam"
 * (or whatever the user calls the negative class via {@see setSpamCategory()}); in a
 * multi-class setup, prefer {@see score()} and inspect the probabilities directly.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class NaiveBayesClassifier implements ClassifierInterface
{
	/**
	 * The version of the saved-state shape this class writes, stored as `formatVersion` in
	 * every payload and per-token metadata.  A payload without it was written by prado-bayesian 0.1.0 and is
	 * read as version 1; a payload from a later version than this is refused with
	 * `bayesian_model_format_unsupported`, so a newer shape is never silently misread.
	 */
	public const FORMAT_VERSION = 2;

	/** The default of {@see setMaxDocumentBytes() MaxDocumentBytes}: 1 MiB. */
	public const DEFAULT_MAX_DOCUMENT_BYTES = 1 << 20;

	/** The default of {@see setMaxDocumentTokens() MaxDocumentTokens}. */
	public const DEFAULT_MAX_DOCUMENT_TOKENS = 10000;

	/** The largest smoothing constant; beyond it every score is lost to rounding. */
	public const MAX_ALPHA = 1e12;

	/** @var ?string The model identifier (used as the storage key when persisted). */
	private ?string $name = null;

	/** @var TokenizerInterface The tokenizer that turns text into features. */
	private TokenizerInterface $tokenizer;

	/** @var ?StorageInterface The storage backend. */
	private ?StorageInterface $storage = null;

	/** @var VocabularyInterface The vocabulary owned by the classifier. */
	protected VocabularyInterface $vocabulary;

	/** @var bool Whether per-token TF-IDF re-weighting is applied to the log-scores. */
	protected bool $useTfidf = true;

	/** @var float The Laplace smoothing constant (the "alpha"). */
	protected float $alpha = 1.0;

	/** @var string The label treated as "spam" by {@see isSpam()}. */
	private string $spamCategory = 'spam';

	/** @var ?TemperatureScaling The calibration {@see score()} applies, when one is installed. */
	private ?TemperatureScaling $calibration = null;

	/**
	 * @var array<string, array<string, mixed>> State other classes keep with the model
	 * (a tagger's per-label calibrations, say), saved and loaded with it, keyed by owner.
	 */
	private array $extra = [];

	/** @var int The most bytes of text one document may have; 0 for no limit. */
	private int $maxDocumentBytes = self::DEFAULT_MAX_DOCUMENT_BYTES;

	/** @var int The most distinct tokens one document may have; 0 for no limit. */
	private int $maxDocumentTokens = self::DEFAULT_MAX_DOCUMENT_TOKENS;

	/** @var ?array{0: string[], 1: array<string, int>} The document being scored and its counts, shared by the categories. */
	private ?array $aggregated = null;

	/**
	 * Initializes the classifier with a default {@see WordTokenizer}.
	 */
	public function __construct()
	{
		$this->tokenizer = new WordTokenizer();
		$this->vocabulary = new Vocabulary();
	}

	/**
	 * Trains the classifier on a labeled training set.
	 * @param TrainingSet $set The training set.
	 * @throws InvalidValueException When the training set is empty.
	 */
	public function train(TrainingSet $set): void
	{
		if ($set->getIsEmpty()) {
			throw new InvalidValueException('bayesian_training_set_empty');
		}
		foreach ($set->each() as $category => $document) {
			$this->trainOne($category, $document);
		}
	}

	/**
	 * Adds one document to a category.
	 * @param string $category The category name.
	 * @param string|string[] $document The document.
	 * @throws InvalidValueException When the category name is empty or invalid, or the
	 * document is too large or holds a token that cannot be used.
	 */
	public function trainOne(string $category, $document): void
	{
		$this->trainInto([$category], $document);
	}

	/**
	 * Adds one document to each of several categories, as a {@see \Belisoful\Bayesian\Tagger}
	 * does with its labels: to all of them or, when anything fails, to none.
	 * @param string[] $categories The category names; a repeated one counts once.
	 * @param string|string[] $document The document.
	 * @throws InvalidValueException When a category name is empty or invalid, or the document
	 * is too large or holds a token that cannot be used.
	 */
	public function trainInto(array $categories, $document): void
	{
		$categories = $this->assertCategories($categories);
		$tokens = $this->tokenize($document);
		$vocabulary = $this->vocabulary;
		if ($vocabulary instanceof LazyVocabulary) {
			// Storage-backed: write this document's deltas rather than accumulating a whole
			// model in the process.  The cost is the document, not the model.
			$vocabulary->applyDocument($categories, $tokens, $this->exportTokenMeta());
			$this->onTrainingChanged();
			return;
		}
		if ($this->tokenStorage() === null && !mb_check_encoding($tokens, 'UTF-8')) {
			// The model is saved as JSON, which cannot hold it: refusing the document now
			// loses one document, refusing the save later loses the model.
			throw new InvalidValueException('bayesian_document_token_invalid', 'it is not valid UTF-8');
		}
		foreach ($categories as $category) {
			$vocabulary->addDocument($category, $tokens);
		}
		$this->onTrainingChanged();
	}

	/**
	 * Checks a list of category names.
	 * @param string[] $categories The names.
	 * @throws InvalidValueException When one is empty, not UTF-8, or contains a null byte.
	 * @return string[] The distinct names, in order.
	 */
	private function assertCategories(array $categories): array
	{
		$out = [];
		foreach ($categories as $category) {
			$category = (string) $category;
			if ($category === '') {
				throw new InvalidValueException('bayesian_category_required');
			}
			if (str_contains($category, "\0") || !mb_check_encoding($category, 'UTF-8')) {
				throw new InvalidValueException('bayesian_category_invalid', TokenizerFactory::scrubText($category));
			}
			if (!in_array($category, $out, true)) {
				$out[] = $category;
			}
		}
		return $out;
	}

	/**
	 * Returns the tokens of a document as training and scoring see them, within the limits of
	 * {@see setMaxDocumentBytes()} and {@see setMaxDocumentTokens()}.
	 * @param string|string[] $document The document: text, or a list of tokens.
	 * @throws InvalidValueException When the document is too large or an element of the list
	 * is not a string.
	 * @return string[] The tokens, in order.
	 */
	public function tokenize($document): array
	{
		if (is_array($document)) {
			$tokens = [];
			foreach (Payload::list($document) as $token) {
				if (!is_scalar($token) && !($token instanceof \Stringable)) {
					throw new InvalidValueException('bayesian_document_token_invalid', 'it is of type ' . get_debug_type($token));
				}
				$tokens[] = (string) $token;
			}
		} else {
			$document = (string) $document;
			if ($this->maxDocumentBytes > 0 && strlen($document) > $this->maxDocumentBytes) {
				throw new InvalidValueException('bayesian_document_too_large', (string) strlen($document), 'bytes', (string) $this->maxDocumentBytes);
			}
			$tokens = $this->tokenizer->tokenize($document);
		}
		if ($this->maxDocumentTokens > 0 && count($tokens) > $this->maxDocumentTokens) {
			// Counted by sorting, not with array keys: a text can be written so that all its
			// words share a hash, and counting would then take the time the limit is to save.
			// Sorted in batches, to need no second copy of a long list and to stop at the
			// limit; a batch is at least as long as the result so far, which keeps the
			// repeated sorting in proportion to the document.
			$distinct = [];
			$total = count($tokens);
			for ($offset = 0; $offset < $total; $offset += $size) {
				$size = max(16384, count($distinct));
				$sorted = array_merge($distinct, array_slice($tokens, $offset, $size));
				sort($sorted, SORT_STRING);
				$distinct = [];
				$previous = null;
				foreach ($sorted as $token) {
					if ($token !== $previous) {
						$distinct[] = $token;
						$previous = $token;
					}
				}
				if (count($distinct) > $this->maxDocumentTokens) {
					throw new InvalidValueException('bayesian_document_too_large', (string) count($distinct), 'or more distinct tokens', (string) $this->maxDocumentTokens);
				}
			}
		}
		return $tokens;
	}

	/**
	 * Withdraws every document of a training set, reversing {@see train()}.
	 * @param TrainingSet $set The training set.
	 * @throws InvalidValueException When the training set is empty.
	 */
	public function untrain(TrainingSet $set): void
	{
		if ($set->getIsEmpty()) {
			throw new InvalidValueException('bayesian_training_set_empty');
		}
		foreach ($set->each() as $category => $document) {
			$this->untrainOne($category, $document);
		}
	}

	/**
	 * Withdraws one document from a category, reversing {@see trainOne()} for the same text
	 * (or the same pre-tokenized list).  Every count stops at zero, a token no document
	 * contains any more leaves the vocabulary, and a category left without documents is
	 * removed, so the model ends as it would have without the document.  Withdrawing a document
	 * that was never trained, or from a category that does not exist, changes nothing beyond
	 * the clamped counts.
	 * @param string $category The category name.
	 * @param string|string[] $document The document.
	 * @throws InvalidValueException When the category name is empty or invalid, or the
	 * document is too large or holds a token that cannot be used.
	 */
	public function untrainOne(string $category, $document): void
	{
		$this->untrainFrom([$category], $document);
	}

	/**
	 * Withdraws one document from each of several categories, reversing {@see trainInto()}:
	 * from all of them or, when anything fails, from none.
	 * @param string[] $categories The category names; a repeated one counts once.
	 * @param string|string[] $document The document.
	 * @throws InvalidValueException When a category name is empty or invalid, or the document
	 * is too large or holds a token that cannot be used.
	 */
	public function untrainFrom(array $categories, $document): void
	{
		$categories = $this->assertCategories($categories);
		$tokens = $this->tokenize($document);
		$vocabulary = $this->vocabulary;
		if ($vocabulary instanceof LazyVocabulary) {
			$vocabulary->withdrawDocument($categories, $tokens, $this->exportTokenMeta());
			$this->onTrainingChanged();
			return;
		}
		foreach ($categories as $category) {
			$vocabulary->removeDocument($category, $tokens);
		}
		$this->onTrainingChanged();
	}

	/**
	 * Hook called whenever the training statistics change (after {@see trainOne()},
	 * {@see untrainOne()} and {@see importState()}), so subclasses can drop derived caches.
	 */
	protected function onTrainingChanged(): void
	{
	}

	/**
	 * Classifies a document.
	 * @param string|string[] $document The document.
	 * @throws InvalidOperationException `bayesian_classifier_not_trained` when no training has
	 * been recorded; `bayesian_classifier_score_undefined` when the classifier is trained but
	 * every category scores -INF or NaN (e.g. training produced no tokens at all).
	 * @return string The predicted category.
	 */
	public function classify($document): string
	{
		if (!$this->getIsTrained()) {
			throw new InvalidOperationException('bayesian_classifier_not_trained', $this->name ?? '');
		}
		$scores = $this->score($document);
		$best = null;
		$bestScore = -INF;
		foreach ($scores as $category => $score) {
			if (!is_nan($score) && $score > $bestScore) {
				$bestScore = $score;
				$best = $category;
			}
		}
		if ($best === null) {
			throw new InvalidOperationException('bayesian_classifier_score_undefined', $this->name ?? '');
		}
		return (string) $best;
	}

	/**
	 * Returns the normalized score of every category for a document.
	 *
	 * Without a {@see getCalibration() Calibration} the log-posteriors are normalized as they
	 * are, which is a ranking that sums to one rather than a probability; with one they are
	 * scaled by the fitted temperature first, so the value is a probability estimate.
	 * @param string|string[] $document The document.
	 * @return array<string, float> The scores, keyed by category, summing to 1.0; empty when
	 * the classifier is untrained or no category has a finite score.
	 */
	public function score($document): array
	{
		$logScores = $this->logScores($document);
		return $this->calibration !== null ? $this->calibration->apply($logScores) : BayesMath::normalize($logScores);
	}

	/**
	 * Returns the raw log-posterior of every category for a document, before any
	 * normalization or calibration: what {@see calibrate()} fits on and what a custom
	 * calibration would consume.
	 * @param string|string[] $document The document.
	 * @return array<string, float> The log-posteriors, keyed by category; `-INF` for a category
	 * that cannot score the document; empty when the classifier is untrained.
	 */
	public function logScores($document): array
	{
		try {
			return $this->scoreTokens($this->tokenize($document));
		} finally {
			$this->aggregated = null;
		}
	}

	/**
	 * Fits a {@see TemperatureScaling} on held-out labeled documents and installs it, so
	 * {@see score()} returns calibrated probabilities from then on.  The held-out documents
	 * must not be ones the model was trained on: a model is far more confident about its
	 * training data than about anything else.  The fitted calibration is saved with the model.
	 * Refit after substantial further training.
	 * @param TrainingSet $heldOut Labeled documents the model was not trained on.
	 * @throws InvalidOperationException When the classifier has not been trained.
	 * @throws InvalidValueException When the set is empty, or no document of it can be
	 * scored for its label.
	 * @return TemperatureScaling The installed calibration.
	 */
	public function calibrate(TrainingSet $heldOut): TemperatureScaling
	{
		if (!$this->getIsTrained()) {
			throw new InvalidOperationException('bayesian_classifier_not_trained', $this->name ?? '');
		}
		if ($heldOut->getIsEmpty()) {
			throw new InvalidValueException('bayesian_calibration_set_empty');
		}
		$logScores = [];
		$labels = [];
		foreach ($heldOut->each() as $category => $document) {
			$logScores[] = $this->logScores($document);
			$labels[] = (string) $category;
		}
		$calibration = new TemperatureScaling();
		$calibration->fit($logScores, $labels);
		$this->calibration = $calibration;
		return $calibration;
	}

	/**
	 * Returns the calibration {@see score()} applies, or null when scores are uncalibrated.
	 * @return ?TemperatureScaling The calibration, or null.
	 */
	public function getCalibration(): ?TemperatureScaling
	{
		return $this->calibration;
	}

	/**
	 * Installs a calibration (fitted elsewhere, or with a hand-set temperature), or removes it
	 * with null so {@see score()} returns the plain normalized scores again.
	 * @param ?TemperatureScaling $value The calibration, or null.
	 */
	public function setCalibration(?TemperatureScaling $value): void
	{
		$this->calibration = $value;
	}

	/**
	 * Returns whether {@see score()} returns calibrated probabilities.
	 * @return bool Whether a calibration is installed.
	 */
	public function getIsCalibrated(): bool
	{
		return $this->calibration !== null;
	}

	/**
	 * Returns state another class keeps with this model, saved and loaded alongside it.
	 * @param string $owner The owner key, e.g. `tagger`.
	 * @return ?array<string, mixed> The state, or null when the owner has none.
	 */
	public function getExtraState(string $owner): ?array
	{
		return $this->extra[$owner] ?? null;
	}

	/**
	 * Stores state another class keeps with this model, or removes it with null.  The
	 * state must be JSON-serializable; it travels in the saved payload and per-token metadata.
	 * @param string $owner The owner key.
	 * @param ?array<string, mixed> $state The state, or null to remove it.
	 */
	public function setExtraState(string $owner, ?array $state): void
	{
		if ($state === null) {
			unset($this->extra[$owner]);
			return;
		}
		$this->extra[$owner] = $state;
	}

	/**
	 * Computes the log-posterior over categories for a token sequence.
	 *
	 * The smoothing constant `alpha` keeps tokens unseen in a category from zeroing the score:
	 * every (token, category) cell is treated as having seen `alpha` extra observations.
	 * Tokens absent from the whole vocabulary are skipped.  TF-IDF weighting (when enabled)
	 * substitutes the document's raw token count with `1 + log(count)` times the term's IDF —
	 * a long document's repetitions stop dominating the score.
	 * @param string[] $tokens The token sequence.
	 * @return array<string, float> The log-posteriors, keyed by category.
	 */
	protected function scoreTokens(array $tokens): array
	{
		$categories = $this->vocabulary->getCategories();
		if ($categories === []) {
			return [];
		}
		// One batched read for the whole document before any category is scored.  A resident
		// vocabulary ignores this; a storage-backed one turns what would be a lookup per token
		// per category into a single round trip.
		$this->vocabulary->prefetch($tokens);
		$totalDocs = $this->vocabulary->getTotalDocuments();
		$scores = [];
		foreach ($categories as $category) {
			$docCount = $category->getDocumentCount();
			if ($docCount === 0 || $totalDocs === 0) {
				$scores[$category->getName()] = -INF;
				continue;
			}
			$logPrior = log($docCount / $totalDocs);
			$logLikelihood = $this->logLikelihood($tokens, $category, $totalDocs);
			$scores[$category->getName()] = $logPrior + $logLikelihood;
		}
		return $scores;
	}

	/**
	 * Computes the log-likelihood contribution of a token sequence against a category.
	 *
	 * Out-of-vocabulary tokens (never seen in training) are skipped.  Returns -INF when the
	 * smoothed denominator is zero (an empty vocabulary), so the log-posterior is undefined.
	 * @param string[] $tokens The tokens of the document.
	 * @param Category $category The candidate category.
	 * @param int $totalDocs The total document count.
	 * @return float The log-likelihood (sum of per-token log-probabilities).
	 */
	protected function logLikelihood(array $tokens, Category $category, int $totalDocs): float
	{
		$alpha = $this->alpha;
		// Laplace smoothing uses the GLOBAL vocabulary size |V| — the number of distinct terms
		// across the whole corpus, counted once.  (Summing each category's own distinct-token
		// count would double-count every shared term and over-smooth.)
		$denominator = $category->getTotalTokens() + $alpha * $this->vocabulary->getVocabularySize();
		if ($denominator <= 0.0) {
			return -INF;
		}
		$counts = $this->aggregate($tokens);
		$logSum = 0.0;
		foreach ($counts as $token => $count) {
			$token = (string) $token;
			$documentFrequency = $this->vocabulary->getTokenDocumentFrequency($token);
			if ($documentFrequency === 0) {
				continue;
			}
			$weight = $this->useTfidf
				? TfIdf::weight($count, $documentFrequency, $totalDocs)
				: (float) $count;
			if ($weight === 0.0) {
				continue;
			}
			$numerator = $category->getTokenCount($token) + $alpha;
			$logP = log($numerator / $denominator);
			$logSum += $weight * $logP;
		}
		return $logSum;
	}

	/**
	 * Aggregates a token sequence into a (token => count) map of the tokens the vocabulary
	 * has.  The others carry no evidence, and a document can be written so that its words
	 * share a hash: left out, they never meet in one array.
	 * @param string[] $tokens The tokens, prefetched.
	 * @return array<string, int> The counts.
	 */
	protected function aggregate(array $tokens): array
	{
		if ($this->aggregated !== null && $this->aggregated[0] === $tokens) {
			return $this->aggregated[1];
		}
		$counts = [];
		foreach ($tokens as $token) {
			if ($this->vocabulary->hasToken($token)) {
				$counts[$token] = ($counts[$token] ?? 0) + 1;
			}
		}
		$this->aggregated = [$tokens, $counts];
		return $counts;
	}

	/**
	 * Convenience helper for the spam-filter use case: returns true when the document is
	 * more likely to be in the {@see getSpamCategory() spam category} than any other.
	 * @param string|string[] $document The document.
	 * @return bool Whether the document is classified as spam.
	 */
	public function isSpam($document): bool
	{
		return $this->classify($document) === $this->spamCategory;
	}

	/**
	 * Persists the trained state under the configured name.  Requires a storage backend.
	 *
	 * A classifier that loaded a per-token model and still has its name and storage saves the
	 * settings only — alpha, the tokenizer, the calibration, the extra state: its training is
	 * in the storage already, along with that of every other process.
	 * @throws ConfigurationException When name or storage is unset, or the per-token model
	 * this classifier loaded has been deleted.
	 */
	public function save(): void
	{
		if ($this->name === null || $this->name === '') {
			throw new ConfigurationException('bayesian_classifier_name_required');
		}
		if ($this->storage === null) {
			throw new ConfigurationException('bayesian_storage_required');
		}
		if ($this->getIsTokenStorage()) {
			$this->saveTokenModel();
			return;
		}
		$this->storage->save($this->name, $this->exportState());
	}

	/**
	 * Returns whether the configured storage is set up for per-token lookup.
	 * @return bool Whether per-token storage is in use.
	 */
	protected function getIsTokenStorage(): bool
	{
		return $this->tokenStorage() !== null;
	}

	/**
	 * Returns the storage narrowed to {@see TokenStorageInterface} when it is one and is
	 * configured for per-token lookup, or null otherwise.
	 * @return ?TokenStorageInterface The token storage, or null.
	 */
	private function tokenStorage(): ?TokenStorageInterface
	{
		$storage = $this->storage;
		if ($storage instanceof TokenStorageInterface && $storage->getSupportsTokenLookup()) {
			return $storage;
		}
		return null;
	}

	/**
	 * Writes the model to a per-token backend: the scalars and aggregates as metadata, the
	 * per-category totals, and one entry per (token, category).
	 *
	 * The vocabulary must be resident for this — the statistics are being written out, which
	 * means reading all of them.  A classifier that loaded a model lazily has no whole model to
	 * write under another name or into another storage; under its own it writes the settings.
	 * @throws ConfigurationException When the classifier has no name, or the model it loaded
	 * has been deleted.
	 * @throws InvalidOperationException When the vocabulary cannot be enumerated.
	 */
	protected function saveTokenModel(): void
	{
		$modelName = $this->name;
		if ($modelName === null || $modelName === '') {
			throw new ConfigurationException('bayesian_classifier_name_required');
		}
		$storage = $this->tokenStorage();
		if ($storage === null) {
			throw new InvalidOperationException('bayesian_storage_token_mode_required');
		}
		if ($this->vocabulary instanceof LazyVocabulary && $this->vocabulary->getIsStoredIn($storage, $modelName)) {
			if (!$storage->saveTokenMeta($modelName, $this->exportTokenMeta())) {
				throw new ConfigurationException('bayesian_classifier_model_missing', $modelName);
			}
			return;
		}
		if (!$this->vocabulary->getSupportsFullScan()) {
			throw new InvalidOperationException('bayesian_vocabulary_full_scan_unavailable', (string) $this->name);
		}
		$categories = [];
		$tokens = [];
		foreach ($this->vocabulary->getCategories() as $category) {
			$name = $category->getName();
			$categories[$name] = [
				'documentCount' => $category->getDocumentCount(),
				'totalTokens' => $category->getTotalTokens(),
			];
			$documentCounts = $category->getTokenDocumentCounts();
			foreach ($category->getTokenCounts() as $token => $count) {
				$tokens[(string) $token][$name] = [
					'count' => (int) $count,
					'docCount' => (int) ($documentCounts[$token] ?? 0),
				];
			}
		}
		$storage->saveTokenModel($modelName, $this->exportTokenMeta(), $categories, $tokens);
	}

	/**
	 * Builds the model-level state for a per-token save: everything from {@see exportState()}
	 * except the per-token maps, plus the scalars a lazy vocabulary cannot derive.
	 * @return array<string, mixed> The metadata.
	 */
	protected function exportTokenMeta(): array
	{
		// Built directly rather than by stripping exportState(): that walks every category's
		// token maps, which is exactly what a storage-backed vocabulary cannot produce — and
		// this method has to work while training one incrementally.
		$meta = [
			'formatVersion' => self::FORMAT_VERSION,
			'kind' => $this->getKind(),
			'name' => $this->name,
			'alpha' => $this->alpha,
			'useTfidf' => $this->useTfidf,
			'spamCategory' => $this->spamCategory,
			'tokenizer' => $this->exportTokenizer(),
			'tokenMode' => true,
			// The histogram families the storage keeps current for this model, so the
			// aggregates that span the vocabulary can be computed without walking it.
			'histograms' => $this->getHistogramFamilies(),
			'aggregates' => $this->exportAggregates(),
			'calibration' => $this->calibration?->export(),
			'extra' => $this->extra,
		];
		if ($this->vocabulary->getSupportsFullScan()) {
			$meta['totalDocuments'] = $this->vocabulary->getTotalDocuments();
			$meta['vocabularySize'] = $this->vocabulary->getVocabularySize();
			// The categories come back from a table, which has no inherent order; carrying the
			// order here keeps score() returning its keys in the order the categories were
			// first trained, as a resident model does.  The storage keeps it from then on.
			$meta['categoryOrder'] = array_map('strval', $this->vocabulary->getCategoryNames());
		}
		return $meta;
	}

	/**
	 * Loads a previously-saved trained state by name.  Requires a storage backend.  When the
	 * load fails the classifier keeps the state it had.
	 * @param string $name The model name.
	 * @throws ConfigurationException When storage is unset or the model is unknown.
	 * @throws InvalidValueException When the saved model cannot be used.
	 */
	public function load(string $name): void
	{
		if ($this->storage === null) {
			throw new ConfigurationException('bayesian_storage_required');
		}
		if ($this->getIsTokenStorage()) {
			$this->loadTokenModel($name);
			return;
		}
		$payload = $this->storage->load($name);
		if ($payload === null) {
			throw new ConfigurationException('bayesian_classifier_model_missing', $name);
		}
		$this->importState($payload, $name);
		$this->name = $name;
	}

	/**
	 * Loads a model from a per-token backend, binding the classifier to a
	 * {@see LazyVocabulary} that reads statistics a document at a time.
	 *
	 * After this the classifier scores normally but holds only the scalars and categories; the
	 * per-token statistics stay in storage and arrive one batched query per classification.
	 * @param string $name The model name.
	 * @throws ConfigurationException When the model is unknown.
	 * @throws InvalidValueException When the payload belongs to another classifier variant
	 * or a newer saved-state format.
	 * @throws InvalidOperationException When the storage is not configured for per-token lookup.
	 */
	protected function loadTokenModel(string $name): void
	{
		$storage = $this->tokenStorage();
		if ($storage === null) {
			throw new InvalidOperationException('bayesian_storage_token_mode_required');
		}
		$meta = $storage->loadTokenMeta($name);
		if ($meta === null) {
			throw new ConfigurationException('bayesian_classifier_model_missing', $name);
		}
		$this->assertFormatVersion($meta, $name);
		$kind = $meta['kind'] ?? null;
		if (is_string($kind) && $kind !== '' && !in_array($kind, $this->getCompatibleKinds(), true)) {
			throw new InvalidValueException('bayesian_classifier_kind_mismatch', $kind, $this->getKind());
		}
		$vocabulary = new LazyVocabulary($storage, $name);
		$vocabulary->initialize($meta, $storage->loadTokenCategories($name));
		$this->replaceState($vocabulary, $meta);
		$this->importAggregates(Payload::map($meta['aggregates'] ?? null));
		$this->name = $name;
	}

	/**
	 * Returns the {@see TokenHistogram} families this classifier computes its
	 * likelihood from.  A per-token storage keeps exactly these current for the model.
	 *
	 * The base classifier needs none: every term of the multinomial likelihood comes from the
	 * document's own tokens.
	 * @return string[] The family letters.
	 */
	protected function getHistogramFamilies(): array
	{
		return [];
	}

	/**
	 * Returns whether {@see getTokenHistograms()} can answer for the current vocabulary, without
	 * counting or reading anything.
	 * @return bool Whether token histograms are available.
	 */
	protected function getHasTokenHistograms(): bool
	{
		$vocabulary = $this->vocabulary;
		return $vocabulary->getSupportsFullScan()
			|| ($vocabulary instanceof LazyVocabulary && $vocabulary->getSupportsTokenHistograms());
	}

	/**
	 * Returns the token histograms of {@see getHistogramFamilies()} for the current vocabulary:
	 * counted here when the vocabulary is resident, read from the storage when it is not.
	 * @return ?array<string, array<string, array<int, int>>> The histograms, as family =>
	 * category => value => token count; null when the vocabulary is storage-backed and its
	 * storage keeps no histograms.
	 */
	protected function getTokenHistograms(): ?array
	{
		$families = $this->getHistogramFamilies();
		$vocabulary = $this->vocabulary;
		if ($vocabulary->getSupportsFullScan()) {
			return TokenHistogram::fromVocabulary($vocabulary, $families);
		}
		return $vocabulary instanceof LazyVocabulary ? $vocabulary->getTokenHistograms($families) : null;
	}

	/**
	 * Returns the derived quantities that cost a full pass over the vocabulary to compute, so
	 * they can travel with a per-token model.
	 *
	 * The base classifier has none: every term of the multinomial likelihood comes from the
	 * document's own tokens.  {@see BernoulliNaiveBayes} and {@see ComplementNaiveBayes}
	 * override this, because theirs cannot be recomputed against a vocabulary that cannot be
	 * enumerated.
	 * @return array<string, mixed> The aggregates.
	 */
	protected function exportAggregates(): array
	{
		return [];
	}

	/**
	 * Restores the aggregates written by {@see exportAggregates()}.
	 * @param array<string, mixed> $aggregates The stored aggregates.
	 */
	protected function importAggregates(array $aggregates): void
	{
	}

	/**
	 * Builds the JSON-serializable state representation of the trained classifier.
	 *
	 * The shape is shared by all storage backends: a "kind" marker ({@see getKind()}) so a
	 * loader can refuse a payload from a different classifier variant, the per-category
	 * statistics, the document-frequency map, and the configuration that affects the math
	 * (alpha, TF-IDF flag, spam category, and the tokenizer class + settings).
	 * @return array<string, mixed> The state payload.
	 */
	protected function exportState(): array
	{
		$categories = [];
		foreach ($this->vocabulary->getCategories() as $category) {
			$categories[] = [
				'name' => $category->getName(),
				'documentCount' => $category->getDocumentCount(),
				'tokenCounts' => $category->getTokenCounts(),
				'tokenDocumentCounts' => $category->getTokenDocumentCounts(),
				'totalTokens' => $category->getTotalTokens(),
			];
		}
		return [
			'formatVersion' => self::FORMAT_VERSION,
			'kind' => $this->getKind(),
			'name' => $this->name,
			'alpha' => $this->alpha,
			'useTfidf' => $this->useTfidf,
			'spamCategory' => $this->spamCategory,
			'tokenizer' => $this->exportTokenizer(),
			'categories' => $categories,
			'documentFrequency' => $this->vocabulary->getDocumentFrequency(),
			'totalDocuments' => $this->vocabulary->getTotalDocuments(),
			'calibration' => $this->calibration?->export(),
			'extra' => $this->extra,
		];
	}

	/**
	 * Returns the "kind" marker written into the saved state, identifying the classifier variant.
	 * @return string The kind.
	 */
	protected function getKind(): string
	{
		return 'naive-bayes';
	}

	/**
	 * Returns the kind markers this classifier can load.  The base and multinomial classifiers
	 * are mathematically identical, so each accepts the other's payload.
	 * @return string[] The accepted kinds.
	 */
	protected function getCompatibleKinds(): array
	{
		return ['naive-bayes', 'multinomial-naive-bayes'];
	}

	/**
	 * Refuses a payload written in a saved-state format newer than this class reads.
	 * @param array<string, mixed> $payload The payload or per-token metadata.
	 * @param string $name The model name, for the message.
	 * @throws InvalidValueException When the payload's `formatVersion` exceeds {@see FORMAT_VERSION}.
	 */
	protected function assertFormatVersion(array $payload, string $name): void
	{
		$version = Payload::int($payload['formatVersion'] ?? null, 1);
		if ($version > self::FORMAT_VERSION) {
			throw new InvalidValueException('bayesian_model_format_unsupported', $name, (string) $version, (string) self::FORMAT_VERSION);
		}
	}

	/**
	 * Restores a state payload produced by {@see exportState()}.
	 * @param array<string, mixed> $payload The payload.
	 * @param ?string $name The model name being loaded, for error messages; the payload's own
	 * name when null.
	 * @throws InvalidValueException When the payload's format is newer than this class
	 * reads, its kind marker belongs to a different classifier variant, or its tokenizer state
	 * names a class that is not a tokenizer.
	 */
	protected function importState(array $payload, ?string $name = null): void
	{
		$name ??= Payload::string($payload['name'] ?? null, $this->name ?? '');
		$this->assertFormatVersion($payload, $name);
		$kind = $payload['kind'] ?? null;
		if (is_string($kind) && $kind !== '' && !in_array($kind, $this->getCompatibleKinds(), true)) {
			throw new InvalidValueException('bayesian_classifier_kind_mismatch', $kind, $this->getKind());
		}
		if (!empty($payload['tokenMode'])) {
			// The two layouts share a metadata row, so a per-token model read through the blob
			// path arrives as a payload with no categories and no token maps.  That would
			// import cleanly as an untrained classifier and classify everything as whatever the
			// empty model says, which is the worst possible failure: silent.
			throw new InvalidValueException('bayesian_classifier_token_mode_payload', Payload::string($payload['name'] ?? null));
		}
		$categories = [];
		foreach (Payload::list($payload['categories'] ?? null) as $row) {
			$row = Payload::map($row);
			$cat = new Category(Payload::string($row['name'] ?? null));
			$cat->setStats(
				Payload::count($row['documentCount'] ?? null, $name, 'document counts'),
				Payload::countMap($row['tokenCounts'] ?? null, $name, 'token counts'),
				Payload::countMap($row['tokenDocumentCounts'] ?? null, $name, 'token document counts'),
				Payload::count($row['totalTokens'] ?? null, $name, 'token totals')
			);
			$categories[] = $cat;
		}
		$vocabulary = new Vocabulary();
		$vocabulary->setStats(
			$categories,
			Payload::countMap($payload['documentFrequency'] ?? null, $name, 'document frequencies'),
			Payload::count($payload['totalDocuments'] ?? null, $name, 'document total')
		);
		$this->replaceState($vocabulary, $payload);
	}

	/**
	 * Replaces the state of the classifier with a loaded model's: everything that can be
	 * refused is made first and assigned afterwards, so a refused model changes nothing.  The
	 * calibration and the extra state are empty for a model without them (prado-bayesian 0.1.0,
	 * or never calibrated).
	 * @param VocabularyInterface $vocabulary The model's vocabulary.
	 * @param array<string, mixed> $payload The payload or per-token metadata.
	 * @throws InvalidValueException When the settings cannot be used.
	 */
	private function replaceState(VocabularyInterface $vocabulary, array $payload): void
	{
		$alpha = Payload::float($payload['alpha'] ?? null, 1.0);
		if ($alpha > self::MAX_ALPHA) {
			throw new InvalidValueException('bayesian_alpha_invalid', Payload::formatFloat($alpha));
		}
		$tokenizer = $payload['tokenizer'] ?? null;
		$tokenizer = is_array($tokenizer) ? $this->restoreTokenizer(Payload::map($tokenizer)) : $this->tokenizer;
		$calibration = $payload['calibration'] ?? null;
		$calibration = is_array($calibration) ? TemperatureScaling::import(Payload::map($calibration)) : null;

		$this->vocabulary = $vocabulary;
		$this->alpha = $alpha > 0.0 ? $alpha : 1.0;
		$this->useTfidf = Payload::bool($payload['useTfidf'] ?? null, true);
		$this->spamCategory = Payload::string($payload['spamCategory'] ?? null, 'spam');
		$this->tokenizer = $tokenizer;
		$this->calibration = $calibration;
		$this->extra = [];
		foreach (Payload::map($payload['extra'] ?? null) as $owner => $state) {
			if (is_array($state)) {
				$this->extra[$owner] = Payload::map($state);
			}
		}
		$this->onTrainingChanged();
	}

	/**
	 * Serializes the tokenizer (class and settings) for the saved state, via
	 * {@see TokenizerFactory::export()}.
	 * @return array<string, mixed> The tokenizer state.
	 */
	protected function exportTokenizer(): array
	{
		return TokenizerFactory::export($this->tokenizer);
	}

	/**
	 * Makes the tokenizer of a saved-state entry via {@see TokenizerFactory::restore()}: a copy
	 * of the current one with the saved settings when it is of the stored class, otherwise a new
	 * instance.  A state without a class name keeps the current tokenizer (legacy payloads).
	 * @param array<string, mixed> $state The tokenizer state.
	 * @throws InvalidValueException When the stored class is not a tokenizer.
	 * @return TokenizerInterface The tokenizer.
	 */
	protected function restoreTokenizer(array $state): TokenizerInterface
	{
		return TokenizerFactory::restore($state, $this->tokenizer) ?? $this->tokenizer;
	}

	/**
	 * Returns the model name used as the storage key by {@see save()} and {@see load()}.
	 * @return ?string The name, or null when the classifier is unnamed.
	 */
	public function getName(): ?string
	{
		return $this->name;
	}

	/**
	 * Sets the model name used as the storage key.  An empty string is normalized to null, so
	 * `Name=""` in a configuration leaves the classifier unnamed rather than keying on `''`.
	 * @param ?string $value The name.
	 */
	public function setName(?string $value): void
	{
		$this->name = $value === '' ? null : $value;
	}

	/**
	 * Returns the tokenizer that turns input text into feature tokens.  Defaults to a
	 * {@see WordTokenizer} when none has been set.
	 * @return TokenizerInterface The tokenizer.
	 */
	public function getTokenizer(): TokenizerInterface
	{
		return $this->tokenizer;
	}

	/**
	 * Sets the tokenizer.  Changing it after training invalidates the learned vocabulary,
	 * because the stored tokens were produced by the previous tokenizer; retrain (or
	 * {@see load()} a model saved with the new tokenizer) before classifying again.
	 * @param TokenizerInterface $value The tokenizer.
	 */
	public function setTokenizer(TokenizerInterface $value): void
	{
		$this->tokenizer = $value;
	}

	/**
	 * Returns the most bytes of text one document may have; 0 for no limit.
	 * @return int The limit.
	 */
	public function getMaxDocumentBytes(): int
	{
		return $this->maxDocumentBytes;
	}

	/**
	 * Sets the most bytes of text one document may have, for training and scoring alike.  A
	 * longer one is refused with `bayesian_document_too_large`: the n-grams of a text can take
	 * a hundred times its size in memory, and running out ends the process.  The limit belongs to
	 * this object and is not saved with the model.
	 * @param int $value The limit; values below 1 mean no limit.
	 */
	public function setMaxDocumentBytes(int $value): void
	{
		$this->maxDocumentBytes = max(0, $value);
	}

	/**
	 * Returns the most distinct tokens one document may have; 0 for no limit.
	 * @return int The limit.
	 */
	public function getMaxDocumentTokens(): int
	{
		return $this->maxDocumentTokens;
	}

	/**
	 * Sets the most distinct tokens one document may have, for training and scoring alike.  A
	 * document with more is refused with `bayesian_document_too_large`.  The limit bounds the
	 * time a text can take whose words were chosen to collide in PHP's hash tables, which
	 * grows with the square of their number.  It belongs to this object and is not saved with
	 * the model.
	 * @param int $value The limit; values below 1 mean no limit.
	 */
	public function setMaxDocumentTokens(int $value): void
	{
		$this->maxDocumentTokens = max(0, $value);
	}

	/**
	 * Returns the storage backend used by {@see save()} and {@see load()}.
	 * @return ?StorageInterface The storage, or null when none is configured.
	 */
	public function getStorage(): ?StorageInterface
	{
		return $this->storage;
	}

	/**
	 * Sets the storage backend.  With no storage configured, {@see save()} and {@see load()}
	 * raise a configuration exception rather than silently doing nothing.
	 * @param ?StorageInterface $value The storage.
	 */
	public function setStorage(?StorageInterface $value): void
	{
		$this->storage = $value;
	}

	/**
	 * Returns the learned vocabulary: the per-category token counts and document frequencies
	 * accumulated by training.  The instance is live, not a copy — training mutates it.
	 * @return VocabularyInterface The vocabulary.
	 */
	public function getVocabulary(): VocabularyInterface
	{
		return $this->vocabulary;
	}

	/**
	 * Returns whether the classifier has anything to classify with, i.e. whether its
	 * vocabulary is non-empty after training or a {@see load()}.
	 * @return bool Whether the classifier has been trained.
	 */
	public function getIsTrained(): bool
	{
		return !$this->vocabulary->getIsEmpty();
	}

	/**
	 * Returns whether token contributions are re-weighted by TF-IDF at classification time.
	 * @return bool Whether TF-IDF re-weighting is applied.
	 */
	public function getUseTfidf(): bool
	{
		return $this->useTfidf;
	}

	/**
	 * Sets whether token contributions are re-weighted by TF-IDF, damping terms that occur in
	 * most documents.  The flag is part of the saved payload, so a model reloads with the
	 * same weighting it was trained under.
	 * @param bool $value Whether to apply TF-IDF re-weighting.
	 */
	public function setUseTfidf(bool $value): void
	{
		$this->useTfidf = $value;
	}

	/**
	 * Returns the Laplace (additive) smoothing constant added to every token count, which
	 * keeps an unseen token from zeroing out a category's probability.
	 * @return float The Laplace smoothing constant.
	 */
	public function getAlpha(): float
	{
		return $this->alpha;
	}

	/**
	 * Sets the Laplace smoothing constant.  It must be positive: with zero or negative alpha
	 * the smoothed probabilities are 0, negative, or undefined and every score degenerates.
	 * @param float $value The Laplace smoothing constant (> 0).
	 * @throws InvalidValueException When the value is not positive, or above {@see MAX_ALPHA}.
	 */
	public function setAlpha(float $value): void
	{
		if (!($value > 0.0) || $value > self::MAX_ALPHA) {
			throw new InvalidValueException('bayesian_alpha_invalid', Payload::formatFloat($value));
		}
		$this->alpha = $value;
	}

	/**
	 * Returns the category name treated as "spam" by {@see isSpam()}, and the key looked up in
	 * the {@see score()} map by the spam-filter convenience path.
	 * @return string The spam category.
	 */
	public function getSpamCategory(): string
	{
		return $this->spamCategory;
	}

	/**
	 * Sets the category name treated as "spam" by the spam-filter convenience methods.  It is
	 * an ordinary category label — the classifier itself is not spam-specific.
	 * @param string $value The spam category.
	 */
	public function setSpamCategory(string $value): void
	{
		$this->spamCategory = $value;
	}
}
