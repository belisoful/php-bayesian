<?php

/**
 * TokenStorageInterface interface file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Storage;

/**
 * TokenStorageInterface interface.
 *
 * A storage backend that can serve a model's statistics **per token** rather than only as one
 * payload.  It is the seam behind {@see \Belisoful\Bayesian\Vocabulary\LazyVocabulary}, which
 * lets a classifier score a document by reading the statistics of that document's tokens
 * instead of loading the whole model into the process.
 *
 * The interface extends {@see StorageInterface} rather than replacing it: a backend implementing
 * it still stores and returns whole payloads, so the same class can serve both modes and a
 * classifier can keep using the blob path when that is what fits.
 *
 * Two properties of the contract matter more than the method list:
 *
 * - **{@see loadTokens()} takes an array.**  It is the whole point.  A per-token method would
 *   be a lookup for every token of every document, where this is one round trip for the
 *   document.  Implementations must answer it in a bounded number of queries regardless of how
 *   many tokens are asked for, chunking internally if the driver limits bind parameters.
 * - **Derived quantities are not stored.**  A token's corpus-wide document frequency is the sum
 *   of its per-category document counts, and its corpus-wide occurrence count the sum of its
 *   per-category counts, because a training document belongs to exactly one category.  Both
 *   therefore come out of the same rows {@see loadTokens()} already returns; no separate
 *   vocabulary table is needed, and none can drift out of step.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
interface TokenStorageInterface extends StorageInterface
{
	/**
	 * Returns whether this backend is currently configured to store models per token.  A
	 * backend may implement the interface and still be configured for whole-payload storage.
	 * @return bool Whether per-token mode is active.
	 */
	public function getSupportsTokenLookup(): bool;

	/**
	 * Writes a model in per-token form, replacing any model already stored under the name.
	 *
	 * @param string $name The model name.
	 * @param array<string, mixed> $meta The model-level state: kind, tokenizer configuration,
	 * alpha, the scalar totals, and any classifier aggregates that cannot be recomputed without
	 * a full scan.
	 * @param array<string, array{documentCount:int, totalTokens:int}> $categories The
	 * per-category scalars, keyed by category name.
	 * @param array<string, array<string, array{count:int, docCount:int}>> $tokens The per-token
	 * statistics, keyed by token then by category name.
	 */
	public function saveTokenModel(string $name, array $meta, array $categories, array $tokens): void;

	/**
	 * Returns a model's model-level state, or null when the name is unknown.  The returned
	 * `totalDocuments` and `vocabularySize` are the implementation's own derived counts, which
	 * reflect every write that has landed.
	 * @param string $name The model name.
	 * @return ?array<string, mixed> The metadata, or null.
	 */
	public function loadTokenMeta(string $name): ?array;

	/**
	 * Returns a model's per-category scalars, keyed by category name.
	 * @param string $name The model name.
	 * @return array<string, array{documentCount:int, totalTokens:int}> The category scalars.
	 */
	public function loadTokenCategories(string $name): array;

	/**
	 * Returns the per-category statistics of the given tokens, in one batched read.
	 *
	 * Tokens with no stored row are simply absent from the result; a caller reads that as
	 * out-of-vocabulary. The returned shape is token => category => `['count' => int,
	 * 'docCount' => int]`.
	 * @param string $name The model name.
	 * @param string[] $tokens The tokens to fetch.
	 * @return array<string, array<string, array{count:int, docCount:int}>> The statistics.
	 */
	public function loadTokens(string $name, array $tokens): array;

	/**
	 * Replaces the settings in a stored model's metadata — the tokenizer, alpha, the
	 * calibration, the extra state — and leaves alone what the storage keeps with the counts:
	 * `categoryOrder`, `histograms`, `histogramMode`, `aggregates` and `layoutVersion`.
	 * @param string $name The model name.
	 * @param array<string, mixed> $meta The model-level state.
	 * @return bool Whether the model is stored; when it is not, nothing is written.
	 */
	public function saveTokenMeta(string $name, array $meta): bool;

	/**
	 * Applies one training document's deltas without rewriting the model.
	 *
	 * This is what makes incremental training proportional to the document rather than to the
	 * model: `$tokenDeltas` carries only the tokens the document contained.  Every argument is
	 * an increment, never an absolute value, and implementations must apply it as an atomic
	 * in-store increment inside one atomic unit: several processes applying deltas to one
	 * model at once must all land, and a half-applied document must not be possible.
	 *
	 * Negative deltas are accepted and clamped at zero (what removing a document needs).  The
	 * category's token total goes down by what its tokens really lost, not by what was asked
	 * for, and a token that no category's documents contain any more leaves the vocabulary.  The
	 * model's document total and vocabulary size are derived by the implementation from what it
	 * stores, and {@see loadTokenMeta()} returns the derived values.
	 *
	 * The metadata of a stored model changes only where the write changes it
	 * ({@see \Belisoful\Bayesian\Payload::mergeTokenMeta()}); its settings are replaced by
	 * {@see saveTokenMeta()} and by nothing else.  `$meta` becomes the metadata of a model that is not
	 * stored yet, and an empty one leaves the metadata alone altogether.
	 * @param string $name The model name.
	 * @param string|string[] $category The category the document was filed under, or several:
	 * the deltas are applied to each of them, in the same atomic unit.
	 * @param array<string, array{count?:int, docCount?:int}> $tokenDeltas The per-token increments.
	 * @param array<string, mixed> $meta The model-level state of the writer, or an empty array.
	 * @param array{documentCount?:int, totalTokens?:int} $categoryStats The category's increments.
	 */
	public function applyDeltas(string $name, string|array $category, array $tokenDeltas, array $meta, array $categoryStats): void;
}
