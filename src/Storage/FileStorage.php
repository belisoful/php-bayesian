<?php

/**
 * FileStorage class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Storage;

use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Exception\StorageException;
use Belisoful\Bayesian\Payload;

/**
 * FileStorage class.
 *
 * Persists models to a directory as one JSON file per model, named "<name>.json".  The
 * directory is created on first save if it does not exist; the storage refuses to operate
 * when the directory is unset or unwritable, surfacing the failure as a configuration
 * exception.
 *
 * The JSON encoding uses {@see JSON_UNESCAPED_SLASHES} and {@see JSON_UNESCAPED_UNICODE} so
 * the on-disk files stay human-readable for non-ASCII training data and URLs in token sets.
 * Atomicity is provided by writing to a unique sibling temp file and renaming on success, so a
 * reader never sees a partial file.  A save still replaces the whole model, though: two
 * processes that each load, train and save the same model lose one another's documents.  This
 * is a single-writer backend; concurrent training needs the per-token mode of the SQL or Redis
 * storage.
 *
 * Files are created with {@see setFileMode FileMode} (default `0644`) and the directory with
 * {@see setDirectoryMode DirectoryMode} (default `0755`).  The model's name is the file's, so on
 * a file system that ignores case, as on macOS and Windows, `Alice` and `alice` are one model.  A model holds the tokens of its
 * training data, so tighten these when other accounts on the host must not read it.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class FileStorage implements StorageInterface
{
	/** @var ?string The directory holding the model files. */
	private ?string $directory = null;

	/** @var int The permission bits of a model file. */
	private int $fileMode = 0o644;

	/** @var int The permission bits of a directory this storage creates. */
	private int $directoryMode = 0o755;

	/** @var int The JSON encoding flags. */
	private const JSON_FLAGS = JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE | JSON_PRETTY_PRINT;

	/**
	 * Ensures the storage directory exists; throws when it is missing/unwritable.
	 * @throws ConfigurationException When the directory is unset or cannot be created.
	 */
	private function ensureDirectory(): void
	{
		if ($this->directory === null || $this->directory === '') {
			throw new ConfigurationException('bayesian_storage_directory_required');
		}
		if (!is_dir($this->directory) && !@mkdir($this->directory, $this->directoryMode, true) && !is_dir($this->directory)) {
			throw new ConfigurationException('bayesian_storage_directory_unwritable', $this->directory);
		}
		if (!is_writable($this->directory)) {
			throw new ConfigurationException('bayesian_storage_directory_unwritable', $this->directory);
		}
	}

	/**
	 * Returns the absolute path of the file backing a model.  The name is validated first: a
	 * path separator or null byte in the name could otherwise escape the storage directory
	 * (e.g. "../../etc/passwd"), so such names are rejected rather than resolved, and a name
	 * starting with a dot is rejected because a dotfile would be saved but never listed (the
	 * in-progress temp files are dotfiles by design).
	 * @param string $name The model name.
	 * @throws InvalidValueException When the name is empty, starts with a dot, or contains a path separator or null byte.
	 * @return string The file path.
	 */
	private function path(string $name): string
	{
		if ($name === '' || $name[0] === '.' || strpbrk($name, "/\\\0") !== false) {
			throw new InvalidValueException('bayesian_storage_name_invalid', $name);
		}
		return rtrim($this->directory ?? '', DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR . $name . '.json';
	}

	/**
	 * Persists a payload under a model name.
	 * @param string $name The model name.
	 * @param array<string, mixed> $payload The payload.
	 * @throws ConfigurationException When the directory is unset or unwritable.
	 * @throws StorageException When the JSON encoding or file write fails.
	 */
	public function save(string $name, array $payload): void
	{
		$this->ensureDirectory();
		$path = $this->path($name);
		$encoded = json_encode($payload, self::JSON_FLAGS);
		if ($encoded === false) {
			throw new StorageException('bayesian_storage_encode_failed', json_last_error_msg());
		}
		// Write to a per-call unique temp file in the same directory, then rename it into
		// place: rename() is atomic on the same filesystem, so readers never see a partial
		// file and two concurrent saves of the same model cannot interleave in one temp file.
		$tmp = @tempnam(dirname($path), '.' . basename($path) . '.');
		if ($tmp === false) {
			throw new StorageException('bayesian_storage_save_failed', $path);
		}
		if (@file_put_contents($tmp, $encoded, LOCK_EX) === false) {
			@unlink($tmp);
			throw new StorageException('bayesian_storage_save_failed', $tmp);
		}
		@chmod($tmp, $this->fileMode);
		if (!@rename($tmp, $path)) {
			@unlink($tmp);
			throw new StorageException('bayesian_storage_save_failed', $path);
		}
	}

	/**
	 * Loads a payload by name; null when the directory is unset, the file is missing, or it
	 * does not hold valid JSON.
	 * @param string $name The model name.
	 * @throws InvalidValueException When the name is invalid.
	 * @return ?array<string, mixed> The payload, or null.
	 */
	public function load(string $name): ?array
	{
		if (!$this->hasDirectory()) {
			return null;
		}
		$path = $this->path($name);
		if (!is_file($path)) {
			return null;
		}
		$contents = @file_get_contents($path);
		if ($contents === false) {
			return null;
		}
		$decoded = json_decode($contents, true);
		if (!is_array($decoded)) {
			return null;
		}
		return Payload::map($decoded);
	}

	/**
	 * Returns whether a payload with the given name is stored.
	 * @param string $name The model name.
	 * @throws InvalidValueException When the name is invalid.
	 * @return bool Whether the model is present.
	 */
	public function exists(string $name): bool
	{
		if (!$this->hasDirectory()) {
			return false;
		}
		return is_file($this->path($name));
	}

	/**
	 * Removes a payload.  Removing a non-existent name is a no-op.
	 * @param string $name The model name.
	 * @throws InvalidValueException When the name is invalid.
	 */
	public function delete(string $name): void
	{
		if (!$this->hasDirectory()) {
			return;
		}
		@unlink($this->path($name));
	}

	/**
	 * Returns the names of all stored models, in ascending order by name.  An unset directory
	 * yields an empty list rather than an error, so {@see list()} is safe to call before any
	 * model has been saved.
	 * @return string[] The model names, sorted ascending.
	 */
	public function list(): array
	{
		if (!$this->hasDirectory()) {
			return [];
		}
		// Not glob(), to which a bracket in the name of the directory is a pattern.
		$names = [];
		foreach (is_dir((string) $this->directory) ? (@scandir((string) $this->directory) ?: []) : [] as $file) {
			if ($file[0] !== '.' && str_ends_with($file, '.json')) {
				$names[] = substr($file, 0, -5);
			}
		}
		sort($names, SORT_STRING);
		return $names;
	}

	/**
	 * Returns whether a non-empty directory is configured.  An empty string is treated as
	 * unset so reads and deletes never resolve to the filesystem root.
	 * @return bool Whether a directory is set.
	 */
	private function hasDirectory(): bool
	{
		return $this->directory !== null && $this->directory !== '';
	}

	/**
	 * Returns the storage directory.
	 * @return ?string The directory.
	 */
	public function getDirectory(): ?string
	{
		return $this->directory;
	}

	/**
	 * Sets the storage directory.
	 * @param string $value The directory.
	 */
	public function setDirectory(string $value): void
	{
		$this->directory = $value;
	}

	/**
	 * Returns the permission bits given to a model file.
	 * @return int The mode, e.g. `0644`.
	 */
	public function getFileMode(): int
	{
		return $this->fileMode;
	}

	/**
	 * Sets the permission bits given to a model file (default `0644`).  Accepts an integer or
	 * the octal string a configuration file carries, such as `"0600"`.
	 * @param int|string $value The mode.
	 */
	public function setFileMode($value): void
	{
		$this->fileMode = self::mode($value);
	}

	/**
	 * Returns the permission bits given to a directory this storage creates.
	 * @return int The mode, e.g. `0755`.
	 */
	public function getDirectoryMode(): int
	{
		return $this->directoryMode;
	}

	/**
	 * Sets the permission bits given to a directory this storage creates (default `0755`).
	 * Accepts an integer or the octal string a configuration file carries, such as `"0700"`.
	 * @param int|string $value The mode.
	 */
	public function setDirectoryMode($value): void
	{
		$this->directoryMode = self::mode($value);
	}

	/**
	 * Normalizes a mode given as an integer or an octal string to its permission bits.
	 * @param int|string $value The mode.
	 * @return int The permission bits.
	 */
	private static function mode($value): int
	{
		if (is_string($value)) {
			$value = intval($value, 8);
		}
		return ((int) $value) & 0o777;
	}
}
