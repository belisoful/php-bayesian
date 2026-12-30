<?php

/**
 * Vocabulary class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Vocabulary;

/**
 * Vocabulary class.
 *
 * The vocabulary owned by a classifier: one {@see Category} per label, plus the
 * cross-category totals the classifiers need (the document-frequency map and the total
 * document count).  The vocabulary owns the categories; the classifier owns the vocabulary.
 *
 * Operations are training-time mutations and read-only accessors for the classification path.
 * The vocabulary does not compute probabilities itself — that is the classifier's job — but
 * it does keep the document-frequency map (the number of documents a token appeared in
 * across all categories), which {@see TfIdf} uses to weight the terms of a document being
 * classified.  Category names are array keys, so a purely numeric name is exposed as an
 * integer key by {@see getCategoryNames()}.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class Vocabulary implements VocabularyInterface
{
	/** @var array<string, Category> The categories, keyed by name. */
	private array $categories = [];

	/** @var array<string, int> The document frequency of each token (across all categories). */
	private array $documentFrequency = [];

	/** @var int The total number of training documents across all categories. */
	private int $totalDocuments = 0;

	/** @var int Bumped by every mutation of the vocabulary itself. */
	private int $generation = 0;

	/**
	 * Returns the category with the given name, creating it on first access.
	 * @param string $name The category name.
	 * @return Category The category.
	 */
	public function getOrCreateCategory(string $name): Category
	{
		if (!isset($this->categories[$name])) {
			$this->categories[$name] = new Category($name);
			$this->generation++;
		}
		return $this->categories[$name];
	}

	/**
	 * Returns the mutation counter of the vocabulary itself.  It does not cover changes made
	 * directly to a {@see Category} this vocabulary holds — use
	 * {@see getStateSignature()} for a key that does.
	 * @return int The generation.
	 */
	public function getGeneration(): int
	{
		return $this->generation;
	}

	/**
	 * Returns a token identifying the current state of the vocabulary and every category in
	 * it, for use as a cache key.
	 *
	 * Classifiers cache corpus-wide aggregates that cost O(|V|) to derive — Bernoulli's
	 * absent-token constant and Complement's per-category weight norm.  Those caches must be
	 * discarded whenever any underlying count moves, and {@see getCategories()} hands out live
	 * objects a caller can mutate directly, so a signature over the vocabulary's own counters
	 * would not be enough.  This combines the vocabulary's generation with each category's,
	 * which is O(categories) — a handful of integers — not O(|V|).
	 * @return string The signature.
	 */
	public function getStateSignature(): string
	{
		$parts = [$this->generation, $this->totalDocuments, count($this->categories)];
		foreach ($this->categories as $name => $category) {
			$parts[] = $name . '#' . $category->getGeneration();
		}
		return implode(':', $parts);
	}

	/**
	 * Returns the named category, or null if it does not exist.
	 * @param string $name The category name.
	 * @return ?Category The category, or null.
	 */
	public function getCategory(string $name): ?Category
	{
		return $this->categories[$name] ?? null;
	}

	/**
	 * Returns the categories in the order they were first added.
	 * @return Category[] The categories.
	 */
	public function getCategories(): array
	{
		return array_values($this->categories);
	}

	/**
	 * Returns the category names in the order they were first added.
	 * @return string[] The category names.
	 */
	public function getCategoryNames(): array
	{
		return array_keys($this->categories);
	}

	/**
	 * Returns whether any category has been added.
	 * @return bool Whether the vocabulary is empty.
	 */
	public function getIsEmpty(): bool
	{
		return $this->categories === [];
	}

	/**
	 * Returns the total number of training documents across all categories.
	 * @return int The total.
	 */
	public function getTotalDocuments(): int
	{
		return $this->totalDocuments;
	}

	/**
	 * Returns the number of distinct tokens seen anywhere in the corpus.  Every distinct token
	 * has exactly one entry in the document-frequency map, so its size is |V|.
	 * @return int The vocabulary size.
	 */
	public function getVocabularySize(): int
	{
		return count($this->documentFrequency);
	}

	/**
	 * Returns whether a token was seen anywhere in the corpus.
	 * @param string $token The token.
	 * @return bool Whether the token is in the vocabulary.
	 */
	public function hasToken(string $token): bool
	{
		return isset($this->documentFrequency[$token]);
	}

	/**
	 * Returns the number of training documents containing the token, across all categories.
	 * @param string $token The token.
	 * @return int The document frequency; 0 when the token is unknown.
	 */
	public function getTokenDocumentFrequency(string $token): int
	{
		return $this->documentFrequency[$token] ?? 0;
	}

	/**
	 * Returns the total number of occurrences of the token across every category.  Summed on
	 * demand over the categories, which is O(categories) — a handful — not O(|V|).
	 * @param string $token The token.
	 * @return int The corpus-wide occurrence count.
	 */
	public function getTokenGlobalCount(string $token): int
	{
		$total = 0;
		foreach ($this->categories as $category) {
			$total += $category->getTokenCount($token);
		}
		return $total;
	}

	/**
	 * Returns the total number of token occurrences across every category.
	 * @return int The corpus-wide token total.
	 */
	public function getGlobalTokenTotal(): int
	{
		$total = 0;
		foreach ($this->categories as $category) {
			$total += $category->getTotalTokens();
		}
		return $total;
	}

	/**
	 * No-op: the whole vocabulary is already resident, so there is nothing to fetch.
	 * @param string[] $tokens The tokens that are about to be read.
	 */
	public function prefetch(array $tokens): void
	{
	}

	/**
	 * Returns true: this implementation holds the entire vocabulary in the process.
	 * @return bool Always true.
	 */
	public function getSupportsFullScan(): bool
	{
		return true;
	}

	/**
	 * Returns the document-frequency map (token -> number of documents it appeared in).
	 * @return array<string, int> The document frequencies.
	 */
	public function getDocumentFrequency(): array
	{
		return $this->documentFrequency;
	}

	/**
	 * Records one training document in the named category, adding its token set to the
	 * category's per-token counts and the document-frequency map.  Duplicate tokens in the
	 * document are all counted (so a 5-token document contributes 5 to the category total),
	 * but a single document only contributes 1 to the document frequency of each unique
	 * token it contains.  The category's per-token document count is also incremented once
	 * per unique token (used by Bernoulli NB).
	 * @param string $category The category name.
	 * @param string[] $tokens The document's tokens (with multiplicity).
	 */
	public function addDocument(string $category, array $tokens): void
	{
		$cat = $this->getOrCreateCategory($category);
		$cat->addDocument();
		$this->totalDocuments++;
		$this->generation++;
		$seen = [];
		foreach ($tokens as $token) {
			$cat->addToken($token);
			$seen[$token] = true;
		}
		foreach ($seen as $token => $_) {
			$this->documentFrequency[$token] = ($this->documentFrequency[$token] ?? 0) + 1;
			$cat->addTokenDocument($token);
		}
	}

	/**
	 * Withdraws one training document from the named category, reversing {@see addDocument()}:
	 * the category's document count, its per-token counts and per-token document counts, and
	 * the document-frequency map all go down by what the document contributed, each stopping
	 * at zero.  A token whose document frequency reaches zero leaves the vocabulary (so |V|
	 * shrinks), and a category left without documents is removed.
	 * @param string $category The category name.
	 * @param string[] $tokens The document's tokens (with multiplicity).
	 */
	public function removeDocument(string $category, array $tokens): void
	{
		$cat = $this->categories[$category] ?? null;
		if ($cat === null) {
			return;
		}
		$cat->removeDocument();
		$this->totalDocuments = max(0, $this->totalDocuments - 1);
		$this->generation++;
		$seen = [];
		foreach ($tokens as $token) {
			$token = (string) $token;
			$cat->removeToken($token);
			$seen[$token] = true;
		}
		foreach ($seen as $token => $_) {
			$token = (string) $token;
			if ($cat->getTokenDocumentCount($token) > 0) {
				$cat->removeTokenDocument($token);
				$frequency = ($this->documentFrequency[$token] ?? 0) - 1;
				if ($frequency <= 0) {
					unset($this->documentFrequency[$token]);
				} else {
					$this->documentFrequency[$token] = $frequency;
				}
			}
		}
		if ($cat->getDocumentCount() === 0) {
			unset($this->categories[$category]);
		}
	}

	/**
	 * Replaces the entire vocabulary (used when restoring from storage).
	 * @param Category[] $categories The categories.
	 * @param array<string, int> $documentFrequency The document frequencies.
	 * @param int $totalDocuments The total document count.
	 */
	public function setStats(array $categories, array $documentFrequency, int $totalDocuments): void
	{
		$this->categories = [];
		foreach ($categories as $category) {
			$this->categories[$category->getName()] = $category;
		}
		$this->documentFrequency = $documentFrequency;
		$this->totalDocuments = $totalDocuments < 0 ? 0 : $totalDocuments;
		$this->generation++;
	}
}
