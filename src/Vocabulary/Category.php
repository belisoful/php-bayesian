<?php

/**
 * Category class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Vocabulary;

/**
 * Category class.
 *
 * One category in a Naive Bayes classifier: a name, the count of documents that belong to it,
 * and the per-token occurrence counts (the "category profile").  The classifier's training
 * path increments these counts; the classification path reads them through log-probabilities
 * with Laplace smoothing.
 *
 * The category is mutated by {@see addDocument()} and {@see addToken()} during training, and by
 * their inverses {@see removeDocument()} and {@see removeToken()} when a document is withdrawn;
 * the read-only views are {@see getDocumentCount()}, {@see getTokenCount()},
 * {@see getTotalTokens()}, and {@see getVocabularySize()}.  Every count is clamped at zero, and a
 * token whose count reaches zero leaves its map, so a category that trained and then untrained
 * a document holds exactly what it held before.  Callers should not assume the underlying maps
 * are stable across training.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class Category
{
	/** @var string The category name. */
	private string $name;

	/** @var int The number of training documents in this category. */
	private int $documentCount = 0;

	/** @var array<string, int> The per-token occurrence counts. */
	private array $tokenCounts = [];

	/** @var array<string, int> The per-token document count (number of documents containing the token). */
	private array $documentTokenCounts = [];

	/** @var int The total number of token occurrences across all documents in this category. */
	private int $totalTokens = 0;

	/**
	 * @var int Bumped by every mutation.  Classifiers cache aggregates that are expensive to
	 * derive from these counts (see {@see \Belisoful\Bayesian\Classifier\BernoulliNaiveBayes}),
	 * and a stale aggregate produces a silently wrong score rather than an error — so the
	 * cache key has to notice a change the category's own totals would not reveal, such as
	 * one token's count moving to another token.
	 */
	private int $generation = 0;

	/**
	 * Creates an empty category.  The name is the label the classifier returns for it and is
	 * fixed for the lifetime of the object; counts start at zero and accumulate through
	 * training.
	 * @param string $name The category name.
	 */
	public function __construct(string $name)
	{
		$this->name = $name;
	}

	/**
	 * Returns the category name.
	 * @return string The name.
	 */
	public function getName(): string
	{
		return $this->name;
	}

	/**
	 * Returns the number of training documents in this category.
	 * @return int The document count.
	 */
	public function getDocumentCount(): int
	{
		return $this->documentCount;
	}

	/**
	 * Returns the per-token occurrence counts (live map; do not mutate).
	 * @return array<string, int> The token counts.
	 */
	public function getTokenCounts(): array
	{
		return $this->tokenCounts;
	}

	/**
	 * Returns the count for one token, or 0 when the token is unseen in this category.
	 * @param string $token The token.
	 * @return int The count.
	 */
	public function getTokenCount(string $token): int
	{
		return $this->tokenCounts[$token] ?? 0;
	}

	/**
	 * Returns the total number of token occurrences in this category.
	 * @return int The total.
	 */
	public function getTotalTokens(): int
	{
		return $this->totalTokens;
	}

	/**
	 * Returns the number of distinct tokens seen in this category.
	 * @return int The vocabulary size.
	 */
	public function getVocabularySize(): int
	{
		return count($this->tokenCounts);
	}

	/**
	 * Returns the mutation counter of this category.  It increases on every change and is
	 * never reset, so a cache keyed on it cannot survive a mutation it did not see.
	 * @return int The generation.
	 */
	public function getGeneration(): int
	{
		return $this->generation;
	}

	/**
	 * Increments the document count by one.
	 */
	public function addDocument(): void
	{
		$this->documentCount++;
		$this->generation++;
	}

	/**
	 * Increments the count of one token by the supplied amount (default 1) and adds the same
	 * amount to the total token count.
	 * @param string $token The token.
	 * @param int $count The increment; clamped to >= 1.
	 */
	public function addToken(string $token, int $count = 1): void
	{
		if ($count < 1) {
			$count = 1;
		}
		$this->tokenCounts[$token] = ($this->tokenCounts[$token] ?? 0) + $count;
		$this->totalTokens += $count;
		$this->generation++;
	}

	/**
	 * Increments the document count for a token (used by Bernoulli NB to track the number of
	 * documents in this category that contain the token, regardless of repetition).
	 * @param string $token The token.
	 */
	public function addTokenDocument(string $token): void
	{
		$this->documentTokenCounts[$token] = ($this->documentTokenCounts[$token] ?? 0) + 1;
		$this->generation++;
	}

	/**
	 * Decrements the document count by one, stopping at zero.
	 */
	public function removeDocument(): void
	{
		if ($this->documentCount > 0) {
			$this->documentCount--;
		}
		$this->generation++;
	}

	/**
	 * Decrements the count of one token by the supplied amount (default 1), stopping at zero,
	 * and takes the amount actually removed off the total.  A token whose count reaches zero
	 * leaves the map; a token the category never saw is a no-op.
	 * @param string $token The token.
	 * @param int $count The decrement; clamped to >= 1.
	 */
	public function removeToken(string $token, int $count = 1): void
	{
		if ($count < 1) {
			$count = 1;
		}
		$this->generation++;
		$current = $this->tokenCounts[$token] ?? 0;
		if ($current === 0) {
			return;
		}
		$removed = min($current, $count);
		$this->totalTokens = max(0, $this->totalTokens - $removed);
		if ($current - $removed === 0) {
			unset($this->tokenCounts[$token]);
		} else {
			$this->tokenCounts[$token] = $current - $removed;
		}
	}

	/**
	 * Decrements the number of documents containing a token by one, stopping at zero; a token
	 * whose count reaches zero leaves the map.
	 * @param string $token The token.
	 */
	public function removeTokenDocument(string $token): void
	{
		$this->generation++;
		$current = $this->documentTokenCounts[$token] ?? 0;
		if ($current <= 1) {
			unset($this->documentTokenCounts[$token]);
			return;
		}
		$this->documentTokenCounts[$token] = $current - 1;
	}

	/**
	 * Returns the number of documents in this category that contain the given token.
	 * @param string $token The token.
	 * @return int The per-token document count.
	 */
	public function getTokenDocumentCount(string $token): int
	{
		return $this->documentTokenCounts[$token] ?? 0;
	}

	/**
	 * Returns the per-token document count map (live; do not mutate).
	 * @return array<string, int> The map.
	 */
	public function getTokenDocumentCounts(): array
	{
		return $this->documentTokenCounts;
	}

	/**
	 * Replaces the underlying counts (used when restoring from storage).
	 * @param int $documentCount The document count.
	 * @param array<string, int> $tokenCounts The per-token occurrence counts.
	 * @param array<string, int> $tokenDocumentCounts The per-token document counts.
	 * @param int $totalTokens The total token occurrences.
	 */
	public function setStats(int $documentCount, array $tokenCounts, array $tokenDocumentCounts, int $totalTokens): void
	{
		$this->documentCount = $documentCount < 0 ? 0 : $documentCount;
		$this->tokenCounts = $tokenCounts;
		$this->documentTokenCounts = $tokenDocumentCounts;
		$this->totalTokens = $totalTokens < 0 ? 0 : $totalTokens;
		$this->generation++;
	}
}
