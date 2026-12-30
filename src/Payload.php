<?php

/**
 * Payload class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian;

use Belisoful\Bayesian\Exception\InvalidValueException;

/**
 * Payload class.
 *
 * Reads typed values out of decoded JSON and configuration arrays, whose contents are `mixed`
 * until checked.  A stored model, a per-token metadata row and a module configuration all
 * arrive this way, and every consumer wants an int, a float, a string or a map with a known
 * key type.  These helpers make that conversion explicit and total: a value of the wrong shape
 * becomes the default rather than a notice, a `TypeError` or a silently wrong cast.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
final class Payload
{
	/**
	 * The largest count a model may hold.  It is far above any corpus, and small enough that the
	 * sum over millions of categories is still an integer.
	 */
	public const MAX_COUNT = 1 << 40;

	/**
	 * Returns an integer: ints as they are, floats and numeric strings truncated, booleans as
	 * 0/1; anything else, and a number no integer can hold, is the default.
	 * @param mixed $value The raw value.
	 * @param int $default The value to use when the raw value is not numeric.
	 * @return int The integer.
	 */
	public static function int($value, int $default = 0): int
	{
		if (is_int($value)) {
			return $value;
		}
		if (is_float($value)) {
			// The bounds are exact as floats; NAN and INF fail the comparison.
			return $value >= -9223372036854775808.0 && $value < 9223372036854775808.0 ? (int) $value : $default;
		}
		if (is_bool($value)) {
			return $value ? 1 : 0;
		}
		if (is_string($value) && is_numeric($value)) {
			return self::int($value + 0, $default);
		}
		return $default;
	}

	/**
	 * Returns a count read from a saved model.  A negative or impossibly large one means the
	 * model was damaged or tampered with, and would end in a wrong score or an overflow later.
	 * @param mixed $value The raw value; one that is not numeric is 0.
	 * @param string $model The model name, for the message.
	 * @param string $field What the count is of, for the message.
	 * @throws InvalidValueException When the number is below zero or above {@see MAX_COUNT}.
	 * @return int The count.
	 */
	public static function count($value, string $model, string $field): int
	{
		if (!is_int($value)) {
			if (is_numeric($value) && !((float) $value >= 0.0 && (float) $value <= self::MAX_COUNT)) {
				throw new InvalidValueException('bayesian_model_damaged', $model, $field);
			}
			$value = self::int($value);
		}
		if ($value < 0 || $value > self::MAX_COUNT) {
			throw new InvalidValueException('bayesian_model_damaged', $model, $field);
		}
		return $value;
	}

	/**
	 * Returns the value as a map of string keys to counts, checking each with {@see count()}; a
	 * non-array is an empty map.
	 * @param mixed $value The raw value.
	 * @param string $model The model name, for the message.
	 * @param string $field What the counts are of, for the message.
	 * @throws InvalidValueException When a number cannot be a count.
	 * @return array<string, int> The map.
	 */
	public static function countMap($value, string $model, string $field): array
	{
		$out = [];
		foreach (self::map($value) as $key => $item) {
			$out[$key] = self::count($item, $model, $field);
		}
		return $out;
	}

	/**
	 * Returns a float: ints and floats as they are, numeric strings converted; anything else
	 * is the default.
	 * @param mixed $value The raw value.
	 * @param float $default The value to use when the raw value is not numeric.
	 * @return float The float.
	 */
	public static function float($value, float $default = 0.0): float
	{
		if (is_int($value) || is_float($value)) {
			return (float) $value;
		}
		if (is_string($value) && is_numeric($value)) {
			return (float) $value;
		}
		return $default;
	}

	/**
	 * Returns a string: any scalar converted; anything else is the default.
	 * @param mixed $value The raw value.
	 * @param string $default The value to use when the raw value is not a scalar.
	 * @return string The string.
	 */
	public static function string($value, string $default = ''): string
	{
		if (is_string($value)) {
			return $value;
		}
		if (is_float($value)) {
			return self::formatFloat($value);
		}
		if (is_int($value) || is_bool($value)) {
			return (string) $value;
		}
		return $default;
	}

	/**
	 * Returns a boolean: scalars by PHP's truthiness (so `"0"`, `0` and `""` are false);
	 * anything else is the default.
	 * @param mixed $value The raw value.
	 * @param bool $default The value to use when the raw value is not a scalar.
	 * @return bool The boolean.
	 */
	public static function bool($value, bool $default = false): bool
	{
		if (is_float($value)) {
			// Not a cast, about which PHP 8.5 warns for NAN.
			return $value !== 0.0;
		}
		return is_scalar($value) ? (bool) $value : $default;
	}

	/**
	 * Formats a float, naming `NAN`, `INF` and `-INF` rather than
	 * coercing them (which PHP 8.5 warns about).
	 * @param float $value The value.
	 * @return string The text.
	 */
	public static function formatFloat(float $value): string
	{
		if (is_nan($value)) {
			return 'NAN';
		}
		if (is_infinite($value)) {
			return $value > 0 ? 'INF' : '-INF';
		}
		return (string) $value;
	}

	/**
	 * Returns the value as a map with string keys; a non-array is an empty map.
	 * @param mixed $value The raw value.
	 * @return array<string, mixed> The map.
	 */
	public static function map($value): array
	{
		if (!is_array($value)) {
			return [];
		}
		$out = [];
		foreach ($value as $key => $item) {
			$out[(string) $key] = $item;
		}
		return $out;
	}

	/**
	 * Returns the value as a list; a non-array is an empty list.
	 * @param mixed $value The raw value.
	 * @return array<int, mixed> The list.
	 */
	public static function list($value): array
	{
		return is_array($value) ? array_values($value) : [];
	}

	/**
	 * Returns the value as a map of string keys to integers, converting each entry with
	 * {@see int()}; a non-array is an empty map.
	 * @param mixed $value The raw value.
	 * @return array<string, int> The map.
	 */
	public static function intMap($value): array
	{
		$out = [];
		foreach (self::map($value) as $key => $item) {
			$out[$key] = self::int($item);
		}
		return $out;
	}

	/**
	 * Returns the value as a map of string keys to floats, converting each entry with
	 * {@see float()}; a non-array is an empty map.
	 * @param mixed $value The raw value.
	 * @return array<string, float> The map.
	 */
	public static function floatMap($value): array
	{
		$out = [];
		foreach (self::map($value) as $key => $item) {
			$out[$key] = self::float($item);
		}
		return $out;
	}

	/**
	 * Returns the value as a list of strings, converting each entry with {@see string()} and
	 * dropping entries that are not scalars; a non-array is an empty list.
	 * @param mixed $value The raw value.
	 * @return array<int, string> The list.
	 */
	public static function stringList($value): array
	{
		$out = [];
		foreach (self::list($value) as $item) {
			if (is_scalar($item)) {
				$out[] = self::string($item);
			}
		}
		return $out;
	}

	/**
	 * Brings the stored metadata of a per-token model up to date with a training write.
	 *
	 * A training write owns only what it changes: the order of the categories and the histogram
	 * families.  Everything else — the tokenizer, alpha, the calibration, the extra state —
	 * stays as stored, because the process training may have loaded the model before another one
	 * changed them.  They are written by a save.
	 * @param ?array<string, mixed> $stored The metadata as stored; null when the model is not
	 * there, in which case training a document creates it from the writer's metadata.
	 * @param array<string, mixed> $meta The metadata of the process that trains.
	 * @param array<string, bool> $trained The categories written to that have documents
	 * afterwards, and whether each had none before.
	 * @return ?array<string, mixed> The metadata to store, or null when it needs no change.
	 */
	public static function mergeTokenMeta(?array $stored, array $meta, array $trained): ?array
	{
		if ($meta === [] || ($stored === null && $trained === [])) {
			return null;
		}
		$created = $stored === null;
		// The writer may name the categories of a model that has been deleted since.
		$stored ??= ['categoryOrder' => [], 'aggregates' => []] + $meta;
		$merged = $stored;
		$order = self::stringList($stored['categoryOrder'] ?? null);
		foreach ($trained as $category => $wasEmpty) {
			$category = (string) $category;
			$known = in_array($category, $order, true);
			if ($known && !$wasEmpty) {
				continue;
			}
			// A category that lost every document starts again as the last one, as it does in a
			// resident vocabulary.
			$order = array_values(array_filter($order, static fn (string $name): bool => $name !== $category));
			$order[] = $category;
		}
		if ($order !== self::stringList($stored['categoryOrder'] ?? null)) {
			$merged['categoryOrder'] = $order;
		}
		$families = TokenHistogram::families($stored['histograms'] ?? null);
		$wanted = TokenHistogram::families(array_merge($families, TokenHistogram::families($meta['histograms'] ?? null)));
		if ($wanted !== $families) {
			$merged['histograms'] = $wanted;
		}
		if (($stored['aggregates'] ?? []) !== []) {
			// Computed at the last full save, so stale from this write on.
			$merged['aggregates'] = [];
		}
		return $merged === $stored && !$created ? null : $merged;
	}

	/**
	 * Replaces the settings in the stored metadata of a per-token model — the tokenizer, alpha,
	 * the calibration, the extra state — and keeps what the storage maintains with the counts.
	 * @param array<string, mixed> $stored The metadata as stored.
	 * @param array<string, mixed> $meta The metadata holding the new settings.
	 * @return array<string, mixed> The metadata to store.
	 */
	public static function mergeTokenSettings(array $stored, array $meta): array
	{
		foreach (['categoryOrder', 'histograms', 'histogramMode', 'aggregates', 'layoutVersion'] as $key) {
			unset($meta[$key]);
			if (array_key_exists($key, $stored)) {
				$meta[$key] = $stored[$key];
			}
		}
		return $meta;
	}

	/**
	 * Encodes the model-level metadata of a per-token model as the storages write it.
	 *
	 * The document total and vocabulary size are not stored in the metadata: they are counters
	 * the storage derives from its own rows or keys, and a value from a writer's snapshot would
	 * be stale the moment another writer trained.  The layout version travels with the metadata
	 * so a later release can recognize what it is reading.
	 * @param array<string, mixed> $meta The metadata.
	 * @param int $layoutVersion The storage's per-token layout version.
	 * @throws InvalidValueException When the metadata cannot be JSON-encoded.
	 * @return string The JSON.
	 */
	public static function encodeTokenMeta(array $meta, int $layoutVersion): string
	{
		unset($meta['totalDocuments'], $meta['vocabularySize']);
		$meta['layoutVersion'] = $layoutVersion;
		$encoded = json_encode($meta, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
		if ($encoded === false) {
			throw new InvalidValueException('bayesian_storage_encode_failed', json_last_error_msg());
		}
		return $encoded;
	}
}
