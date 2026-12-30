<?php

/**
 * RedisStorage class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Storage;

use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidOperationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Exception\StorageException;
use Belisoful\Bayesian\Payload;
use Belisoful\Bayesian\TokenHistogram;
use Redis;

/**
 * RedisStorage class.
 *
 * Redis-backed storage for shared hosts and for models shared across processes.  The class
 * refuses to construct itself when the `redis` extension is absent, and surfaces connect
 * failures as configuration exceptions.
 *
 * Two layouts, chosen by {@see setMode Mode}:
 *
 * - **`payload`** (default): the whole model is one JSON string under the model key, with a
 *   Redis set holding the index of model names.  Simple, and right for a model that fits and
 *   has one writer: a save replaces the whole value, so two processes that each load, train
 *   and save the same model lose one another's documents.
 * - **`token`**: the model is spread across a metadata string, two category hashes, a token
 *   set, and one hash per token — so a classifier can score a document by reading only that
 *   document's tokens through {@see \Belisoful\Bayesian\Vocabulary\LazyVocabulary}.
 *   The model is then bounded by Redis rather than by PHP's memory limit, and every training
 *   write is one Lua script applying `HINCRBY` increments, so any number of processes may
 *   train one model at once without losing counts.  Redis still holds the whole model in RAM,
 *   so this raises the per-process ceiling, not the machine's.
 *
 * The per-token layout carries a `layoutVersion` in the metadata.  A model written by prado-bayesian 0.1.0
 * (layout 1) is upgraded in place on first read; a newer layout than this release understands
 * is refused with `bayesian_storage_layout_unsupported`.  Scripts touch keys they derive from
 * the model name, which a Redis Cluster does not permit; use a single Redis instance (or
 * Sentinel-managed replicas) for this storage.
 *
 * Keys are `KeyPrefix` followed by the model name, and the per-token layout appends `:__t:`,
 * `:__catdocs`, `:__cattoks` and `:__toks` to that.  A model name may therefore contain a
 * colon but not the sequence `:__`, and two applications sharing one Redis must set both
 * `KeyPrefix` and `IndexKey` to keep their models apart.
 *
 * The connection is opened lazily on the first call.  Callers can supply a fully configured
 * {@see Redis} instance via {@see setRedis()}, or the host/port/password triple via the matching
 * setters.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class RedisStorage implements HistogramStorageInterface
{
	/** The whole model is stored as one JSON string under the model key. */
	public const MODE_PAYLOAD = 'payload';

	/** The model is stored across per-token hashes, read a document at a time. */
	public const MODE_TOKEN = 'token';

	/**
	 * The per-token layout this release writes.  Layout 1 (prado-bayesian 0.1.0) packed each category's
	 * scalars as one `docs:tokens` string in a single hash and kept the model totals in the
	 * metadata; layout 2 keeps the scalars as integer hash fields so they can be incremented
	 * and derives the totals from the keys.
	 */
	public const TOKEN_LAYOUT_VERSION = 2;

	/** @var string The sequence the per-token sub-keys start with; reserved in model names. */
	private const RESERVED = ':__';

	/** How many times a write is attempted while other processes change the model's metadata. */
	private const MAX_WRITE_ATTEMPTS = 100;

	/**
	 * @var string Lua shared by the scripts that touch histograms: `cells(key, families)`
	 * returns the histogram fields the token stored at `key` counts towards, mirroring
	 * {@see TokenHistogram::contributions()}; `bump(hist, field, by)` moves one field, dropping it
	 * when it reaches zero; `recount(set, hist, prefix, families)` counts the families from
	 * every token hash of the model, which is proportional to the vocabulary, so it runs only
	 * to migrate a model stored before histograms existed, or to repair one.
	 */
	private const HISTOGRAM_LUA = <<<'LUA'
		local function cells(key, families)
			local out = {}
			if families == '' then
				return out
			end
			local fields = redis.call('HGETALL', key)
			local counts = {}
			local docs = {}
			local global = 0
			local contained = 0
			for j = 1, #fields, 2 do
				local kind = string.sub(fields[j], 1, 1)
				local cat = string.sub(fields[j], 2)
				local n = tonumber(fields[j + 1])
				if n > 0 then
					if kind == 'c' then
						counts[cat] = n
						global = global + n
					elseif kind == 'd' then
						docs[cat] = n
						contained = contained + n
					end
				end
			end
			if contained <= 0 then
				return out
			end
			if string.find(families, 'd', 1, true) then
				for cat, n in pairs(docs) do
					out[#out + 1] = 'd' .. string.format('%d', n) .. ':' .. cat
				end
			end
			if string.find(families, 'g', 1, true) then
				out[#out + 1] = 'g' .. string.format('%d', global) .. ':'
			end
			for cat, n in pairs(counts) do
				if string.find(families, 'a', 1, true) then
					out[#out + 1] = 'a' .. string.format('%d', global) .. ':' .. cat
				end
				if string.find(families, 'k', 1, true) then
					out[#out + 1] = 'k' .. string.format('%d', global - n) .. ':' .. cat
				end
			end
			return out
		end
		local function bump(hist, field, by)
			if redis.call('HINCRBY', hist, field, by) <= 0 then
				redis.call('HDEL', hist, field)
			end
		end
		local function recount(set, hist, prefix, families)
			for _, field in ipairs(redis.call('HKEYS', hist)) do
				if string.find(families, string.sub(field, 1, 1), 1, true) then
					redis.call('HDEL', hist, field)
				end
			end
			local totals = {}
			for _, token in ipairs(redis.call('SMEMBERS', set)) do
				for _, field in ipairs(cells(prefix .. token, families)) do
					totals[field] = (totals[field] or 0) + 1
				end
			end
			for field, n in pairs(totals) do
				redis.call('HSET', hist, field, n)
			end
		end

		LUA;

	/**
	 * @var string Lua shared by the scripts that write metadata: `unchanged(key, digest)` says
	 * whether the metadata is still the one the caller read, given by its SHA-1 or empty for
	 * none.  A script that finds it changed does nothing and returns 0, and the caller starts
	 * again from the new metadata.
	 */
	private const UNCHANGED_LUA = <<<'LUA'
		local function unchanged(key, digest)
			local raw = redis.call('GET', key)
			if not raw then
				return digest == ''
			end
			return redis.sha1hex(raw) == digest
		end

		LUA;

	/**
	 * @var string Applies one document's deltas to each of its categories, all in one step.
	 * KEYS are the token set, the histogram hash, the document-count and token-total hashes, the
	 * metadata and the index.  ARGV is the model name, the token-key prefix, the digest of the
	 * metadata read, the metadata to write (empty for none), the histogram families to move and
	 * those to recount instead, the document and token deltas, `1` to list the model in the
	 * index, and the number of categories; then for each category its name and whether the
	 * caller found it with documents; then (token, count, docCount) for each token.
	 *
	 * No count goes below zero and a category's total goes down by what its tokens really lose.
	 * A field left with nothing is removed, and a token that no category's documents contain any
	 * more after a negative document delta is deleted and leaves the token set.  Each token's
	 * histogram cells are taken away before its counts move and given back afterwards, so the
	 * histograms are never out of step with the counts.
	 */
	private const APPLY_SCRIPT = self::HISTOGRAM_LUA . self::UNCHANGED_LUA . <<<'LUA'
		local set, hist, docs, totals, meta, index = KEYS[1], KEYS[2], KEYS[3], KEYS[4], KEYS[5], KEYS[6]
		local prefix, families = ARGV[2], ARGV[5]
		local documentDelta, tokenDelta = tonumber(ARGV[7]), tonumber(ARGV[8])
		local categories = tonumber(ARGV[10])
		if not unchanged(meta, ARGV[3]) then
			return 0
		end
		for c = 1, categories do
			local had = tonumber(redis.call('HGET', docs, ARGV[9 + c * 2]) or '0') > 0 and '1' or '0'
			if had ~= ARGV[10 + c * 2] then
				return 0
			end
		end
		local lost = {}
		for c = 1, categories do
			lost[ARGV[9 + c * 2]] = 0
		end
		-- Moves a field by a delta, not below zero; returns what it held and what it holds.
		local function move(key, field, delta)
			local current = tonumber(redis.call('HGET', key, field) or '0')
			if current + delta < 0 then
				delta = -current
			end
			if delta ~= 0 then
				redis.call('HINCRBY', key, field, string.format('%d', delta))
			end
			return current, current + delta
		end
		for i = 11 + categories * 2, #ARGV, 3 do
			local token, count, documents = ARGV[i], tonumber(ARGV[i + 1]), tonumber(ARGV[i + 2])
			local key = prefix .. token
			for _, field in ipairs(cells(key, families)) do
				bump(hist, field, -1)
			end
			if documents > 0 or (documents == 0 and count >= 0) then
				redis.call('SADD', set, token)
			end
			for c = 1, categories do
				local cat = ARGV[9 + c * 2]
				local before, after = move(key, 'c' .. cat, count)
				if after < before then
					lost[cat] = lost[cat] + before - after
				end
				local _, contained = move(key, 'd' .. cat, documents)
				if after == 0 and contained == 0 then
					redis.call('HDEL', key, 'c' .. cat, 'd' .. cat)
				end
			end
			if documents < 0 then
				local alive = false
				local rest = {}
				local fields = redis.call('HGETALL', key)
				for j = 1, #fields, 2 do
					local n = tonumber(fields[j + 1])
					if string.sub(fields[j], 1, 1) == 'c' then
						rest[string.sub(fields[j], 2)] = n
					elseif n > 0 then
						alive = true
					end
				end
				if not alive then
					for cat, n in pairs(rest) do
						move(totals, cat, -n)
					end
					redis.call('DEL', key)
					redis.call('SREM', set, token)
				end
			end
			for _, field in ipairs(cells(key, families)) do
				bump(hist, field, 1)
			end
		end
		for c = 1, categories do
			local cat = ARGV[9 + c * 2]
			local _, documents = move(docs, cat, documentDelta)
			local change = tokenDelta
			if change < 0 and change < -lost[cat] then
				change = -lost[cat]
			end
			local _, tokens = move(totals, cat, change)
			if documents == 0 and tokens == 0 then
				redis.call('HDEL', docs, cat)
				redis.call('HDEL', totals, cat)
			end
		end
		if ARGV[6] ~= '' then
			recount(set, hist, prefix, ARGV[6])
		end
		if ARGV[9] == '1' then
			redis.call('SADD', index, ARGV[1])
		end
		if ARGV[4] ~= '' then
			redis.call('SET', meta, ARGV[4])
		end
		return 1
		LUA;

	/**
	 * @var string Replaces a model's metadata, recounting histogram families first when any are
	 * named.  KEYS are the metadata, the token set and the histogram hash; ARGV is the digest of
	 * the metadata read, the new metadata, the families, and the token-key prefix.
	 */
	private const META_SCRIPT = self::HISTOGRAM_LUA . self::UNCHANGED_LUA . <<<'LUA'
		if not unchanged(KEYS[1], ARGV[1]) then
			return 0
		end
		if ARGV[3] ~= '' then
			recount(KEYS[2], KEYS[3], ARGV[4], ARGV[3])
		end
		redis.call('SET', KEYS[1], ARGV[2])
		return 1
		LUA;

	/**
	 * @var string Brings a layout-1 model to the current layout: the hash of category scalars
	 * packed as `documents:tokens` is split into the two integer hashes and the metadata is
	 * stamped.  KEYS are the metadata, the packed hash, and the document-count and token-total
	 * hashes; ARGV is the digest of the metadata read and the new metadata, empty for none.
	 */
	private const UPGRADE_SCRIPT = self::UNCHANGED_LUA . <<<'LUA'
		if not unchanged(KEYS[1], ARGV[1]) then
			return 0
		end
		local packed = redis.call('HGETALL', KEYS[2])
		for i = 1, #packed, 2 do
			local documents, tokens = string.match(packed[i + 1], '^(%d+):?(%d*)')
			redis.call('HSET', KEYS[3], packed[i], documents or '0')
			redis.call('HSET', KEYS[4], packed[i], (tokens or '') ~= '' and tokens or '0')
		end
		redis.call('DEL', KEYS[2])
		if ARGV[2] ~= '' then
			redis.call('SET', KEYS[1], ARGV[2])
		end
		return 1
		LUA;

	/**
	 * @var string Deletes a per-token model atomically, so a trainer racing the delete cannot
	 * leave orphan token hashes.  KEYS are the metadata, category, legacy category, token-set,
	 * index and histogram keys; ARGV[1] is the model name and ARGV[2] the token-key prefix.
	 */
	private const DELETE_SCRIPT = <<<'LUA'
		local tokens = redis.call('SMEMBERS', KEYS[5])
		for _, token in ipairs(tokens) do
			redis.call('DEL', ARGV[2] .. token)
		end
		redis.call('DEL', KEYS[1], KEYS[2], KEYS[3], KEYS[4], KEYS[5], KEYS[7])
		redis.call('SREM', KEYS[6], ARGV[1])
		return #tokens
		LUA;

	/** @var string Either {@see MODE_PAYLOAD} or {@see MODE_TOKEN}. */
	private string $mode = self::MODE_PAYLOAD;

	/** @var ?Redis The connection. */
	private ?Redis $redis = null;

	/** @var string The key prefix; the model name is appended to form the storage key. */
	private string $keyPrefix = 'bayesian:model:';

	/** @var string The Redis set key holding the index of model names. */
	private string $indexKey = 'bayesian:models';

	/** @var string The Redis host. */
	private string $host = '127.0.0.1';

	/** @var int The Redis port. */
	private int $port = 6379;

	/** @var float The connect timeout, in seconds. */
	private float $timeout = 2.5;

	/** @var ?string The optional Redis password. */
	private ?string $password = null;

	/** @var int The optional Redis database number. */
	private int $database = 0;

	/** @var array<string, true> The models this instance has verified to be at the current layout. */
	private array $layoutChecked = [];

	/**
	 * Throws when the redis extension is not loaded.
	 * @throws ConfigurationException When ext-redis is missing.
	 */
	public function __construct()
	{
		if (!extension_loaded('redis')) {
			throw new ConfigurationException('bayesian_storage_redis_missing');
		}
	}

	/**
	 * Leaves the password out of what `var_dump()`, `print_r()` and error pages show.
	 * @return array<string, mixed> The state to show.
	 */
	public function __debugInfo(): array
	{
		return [
			'mode' => $this->mode,
			'host' => $this->host,
			'port' => $this->port,
			'database' => $this->database,
			'password' => $this->password === null ? null : '(set)',
			'keyPrefix' => $this->keyPrefix,
			'indexKey' => $this->indexKey,
			'connected' => $this->redis !== null,
		];
	}

	/**
	 * Returns the active Redis connection, opening it lazily from the configured host/port.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @return Redis The connection.
	 */
	private function redis(): Redis
	{
		if ($this->redis !== null) {
			if ($this->redis->getMode() !== Redis::ATOMIC) {
				throw new InvalidOperationException('bayesian_storage_redis_client_unsupported', 'it is inside a transaction or pipeline of the application');
			}
			return $this->redis;
		}
		$redis = new Redis();
		try {
			$connected = $redis->connect($this->host, $this->port, $this->timeout);
		} catch (\RedisException $e) {
			throw new ConfigurationException('bayesian_storage_redis_connect_failed', $this->host . ':' . $this->port . ' (' . $e->getMessage() . ')', $e);
		}
		if (!$connected) {
			throw new ConfigurationException('bayesian_storage_redis_connect_failed', $this->host . ':' . $this->port);
		}
		// phpredis returns false (rather than throwing) for AUTH/SELECT error replies; a
		// silently failed AUTH would make every later command fail with NOAUTH.
		try {
			if ($this->password !== null && $this->password !== '' && !$redis->auth($this->password)) {
				throw new ConfigurationException('bayesian_storage_redis_connect_failed', $this->host . ':' . $this->port . ' (AUTH failed)');
			}
			if ($this->database !== 0 && !$redis->select($this->database)) {
				throw new ConfigurationException('bayesian_storage_redis_connect_failed', $this->host . ':' . $this->port . ' (SELECT ' . $this->database . ' failed)');
			}
		} catch (\RedisException $e) {
			throw new ConfigurationException('bayesian_storage_redis_connect_failed', $this->host . ':' . $this->port . ' (' . $e->getMessage() . ')', $e);
		}
		$redis->setOption(Redis::OPT_SERIALIZER, (string) Redis::SERIALIZER_NONE);
		$this->redis = $redis;
		return $redis;
	}

	/**
	 * Runs commands and turns every way Redis refuses one into a {@see StorageException}: an
	 * exception of the client, or an error it only remembers while the command returns false,
	 * which reads like a key that does not exist.
	 * @template T
	 * @param callable(Redis): T $commands The commands.
	 * @param ?string $key The key being written, or null for a read.
	 * @throws StorageException When Redis refuses, or the connection is lost.
	 * @return T What the commands returned.
	 */
	private function call(callable $commands, ?string $key = null): mixed
	{
		$redis = $this->redis();
		try {
			$redis->clearLastError();
			$result = $commands($redis);
			$error = $redis->getLastError();
			$previous = null;
		} catch (\RedisException $e) {
			$result = null;
			$error = $e->getMessage();
			$previous = $e;
		} finally {
			$this->leaveTransaction($redis);
		}
		if ($error === null) {
			return $result;
		}
		$arguments = $previous === null ? [] : [$previous];
		throw $key === null
			? new StorageException('bayesian_storage_redis_read_failed', $error, ...$arguments)
			: new StorageException('bayesian_storage_redis_write_failed', $key, $error, ...$arguments);
	}

	/**
	 * Brings a client whose transaction or pipeline did not run to its end back to normal; the
	 * application may go on using it, and every later command would only be queued.
	 * @param Redis $redis The client.
	 */
	private function leaveTransaction(Redis $redis): void
	{
		try {
			if ($redis->getMode() !== Redis::ATOMIC) {
				$redis->discard();
			}
		} catch (\RedisException) {
			// The connection is gone, and what was queued with it.
		}
	}

	/**
	 * Runs the queued commands of a transaction or pipeline and checks each of their results.
	 * @param Redis $queue The client, as `multi()` returned it.
	 * @throws \RedisException When one failed.
	 * @return array<int, mixed> The results.
	 */
	private static function execute(Redis $queue): array
	{
		$results = $queue->exec();
		if (!is_array($results) || in_array(false, $results, true)) {
			throw new \RedisException($queue->getLastError() ?? 'a command of the transaction failed');
		}
		return array_values($results);
	}

	/**
	 * Returns the Redis key backing a model: {@see getKeyPrefix KeyPrefix} followed by the
	 * name.  A path separator is harmless here, so a name is rejected only when it is empty,
	 * contains a null byte, contains `:__`, the sequence the per-token sub-keys start with — a
	 * model named `m:__t:x` would share a key with token `x` of model `m` — or names the key of
	 * the index, which the model would overwrite.
	 * @param string $name The model name.
	 * @throws InvalidValueException When the name is invalid.
	 * @return string The storage key.
	 */
	private function key(string $name): string
	{
		if ($name === '' || strpbrk($name, "\0") !== false || str_contains($name, self::RESERVED)) {
			throw new InvalidValueException('bayesian_storage_name_invalid', $name);
		}
		$key = $this->keyPrefix . $name;
		if ($key === $this->indexKey || str_starts_with($this->indexKey, $key . self::RESERVED)) {
			throw new InvalidValueException('bayesian_storage_name_invalid', $name);
		}
		return $key;
	}

	/**
	 * Returns the prefix of a model's per-token hash keys; the raw token follows it.  Redis
	 * keys are binary-safe, so a token needs no escaping — unlike the file backend, where a
	 * token in a path could escape the directory.
	 * @param string $name The model name.
	 * @return string The key prefix.
	 */
	private function tokenKeyPrefix(string $name): string
	{
		return $this->key($name) . self::RESERVED . 't:';
	}

	/**
	 * Returns the hash key holding one token's per-category counts for a model.
	 * @param string $name The model name.
	 * @param string $token The token.
	 * @return string The Redis key.
	 */
	private function tokenKey(string $name, string $token): string
	{
		return $this->tokenKeyPrefix($name) . $token;
	}

	/**
	 * Returns the hash key holding a model's per-category document counts.
	 * @param string $name The model name.
	 * @return string The Redis key.
	 */
	private function categoryDocumentsKey(string $name): string
	{
		return $this->key($name) . self::RESERVED . 'catdocs';
	}

	/**
	 * Returns the hash key holding a model's per-category token totals.
	 * @param string $name The model name.
	 * @return string The Redis key.
	 */
	private function categoryTokensKey(string $name): string
	{
		return $this->key($name) . self::RESERVED . 'cattoks';
	}

	/**
	 * Returns the hash key layout 1 kept a model's packed category scalars under.
	 * @param string $name The model name.
	 * @return string The Redis key.
	 */
	private function legacyCategoriesKey(string $name): string
	{
		return $this->key($name) . self::RESERVED . 'cat';
	}

	/**
	 * Returns the key of the hash holding a model's token histograms, one field per cell
	 * (see {@see TokenHistogram::key()}).
	 * @param string $name The model name.
	 * @return string The key.
	 */
	private function histogramKey(string $name): string
	{
		return $this->key($name) . self::RESERVED . 'hist';
	}

	/**
	 * Returns the set key holding a model's distinct tokens.  Its cardinality is the
	 * vocabulary size, and a delete finds every per-token hash through it without scanning
	 * the keyspace.
	 * @param string $name The model name.
	 * @return string The Redis key.
	 */
	private function tokenSetKey(string $name): string
	{
		return $this->key($name) . self::RESERVED . 'toks';
	}

	/**
	 * Returns the hash field a token's count for a category is stored under.
	 *
	 * The field is one type byte (`c` count, `d` document count) followed by the raw category
	 * name.  A single fixed-width prefix keeps `c`/`d` from ever colliding and keeps the
	 * category unescaped, so any category name round-trips.
	 * @param string $type Either `c` or `d`.
	 * @param string $category The category name.
	 * @return string The hash field.
	 */
	private static function tokenField(string $type, string $category): string
	{
		return $type . $category;
	}

	/**
	 * Parses one token's `HGETALL` hash back into per-category counts.
	 *
	 * The inverse of the {@see tokenField()} encoding: fields are `c<category>` and
	 * `d<category>`, and this regroups them by category into the `{count, docCount}` shape the
	 * lazy vocabulary reads.  A category present with only one of the two fields still yields a
	 * complete pair, the missing half defaulting to zero.
	 * @param array<string, mixed> $hash The raw hash from Redis.
	 * @return array<string, array{count:int, docCount:int}> The per-category counts.
	 */
	private static function parseTokenHash(array $hash): array
	{
		$out = [];
		foreach ($hash as $field => $value) {
			$field = (string) $field;
			if ($field === '') {
				continue;
			}
			$type = $field[0];
			$category = substr($field, 1);
			if ($type !== 'c' && $type !== 'd') {
				continue;
			}
			if (!isset($out[$category])) {
				$out[$category] = ['count' => 0, 'docCount' => 0];
			}
			$out[$category][$type === 'c' ? 'count' : 'docCount'] = Payload::int($value);
		}
		return $out;
	}

	/**
	 * Reads a model's metadata string.
	 * @param string $name The model name.
	 * @throws StorageException When Redis refuses the read.
	 * @return ?string The JSON, or null when absent.
	 */
	private function readRaw(string $name): ?string
	{
		$key = $this->key($name);
		$raw = $this->call(static fn (Redis $redis) => $redis->get($key));
		return is_string($raw) ? $raw : null;
	}

	/**
	 * Decodes a model's metadata string.
	 * @param ?string $raw The JSON, or null.
	 * @return ?array<string, mixed> The metadata, or null when absent or not JSON.
	 */
	private static function decode(?string $raw): ?array
	{
		$decoded = $raw === null ? null : json_decode($raw, true);
		return is_array($decoded) ? Payload::map($decoded) : null;
	}

	/**
	 * Reads and decodes a model's metadata string.
	 * @param string $name The model name.
	 * @throws StorageException When Redis refuses the read.
	 * @return ?array<string, mixed> The metadata, or null when absent or not JSON.
	 */
	private function readMeta(string $name): ?array
	{
		return self::decode($this->readRaw($name));
	}

	/**
	 * Reads a hash.
	 * @param string $key The key.
	 * @throws StorageException When Redis refuses the read.
	 * @return array<string, mixed> The fields; empty when the key does not exist.
	 */
	private function readHash(string $key): array
	{
		return Payload::map($this->call(static fn (Redis $redis) => $redis->hGetAll($key)));
	}

	/**
	 * Runs a script that starts from the metadata read before it, again for as long as another
	 * process changes that in between.
	 * @param string $name The model name.
	 * @param callable(?string, string): ?array{0:string, 1:string[], 2:int} $prepare Given the
	 * metadata string and its digest, makes the script, its keys and arguments, and the number
	 * of keys; null when there is nothing to do.
	 * @throws StorageException When Redis refuses, or the metadata never holds still.
	 * @return bool Whether the script ran.
	 */
	private function evaluateUnchanged(string $name, callable $prepare): bool
	{
		$key = $this->key($name);
		for ($attempt = 1; $attempt <= self::MAX_WRITE_ATTEMPTS; $attempt++) {
			$raw = $this->readRaw($name);
			$call = $prepare($raw, $raw === null ? '' : sha1($raw));
			if ($call === null) {
				return false;
			}
			if ($this->call(static fn (Redis $redis) => $redis->eval(...$call), $key) === 1) {
				return true;
			}
			usleep(random_int(100, 1000));
		}
		throw new StorageException('bayesian_storage_redis_write_failed', $key, 'other processes kept changing the model');
	}

	/**
	 * Persists a payload under a model name.
	 * @param string $name The model name.
	 * @param array<string, mixed> $payload The payload.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @throws InvalidValueException When the name is invalid or the payload cannot be JSON-encoded.
	 * @throws StorageException When Redis refuses the command, or the connection is lost.
	 */
	public function save(string $name, array $payload): void
	{
		$key = $this->key($name);
		$encoded = json_encode($payload, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
		if ($encoded === false) {
			throw new InvalidValueException('bayesian_storage_encode_failed', json_last_error_msg());
		}
		$this->call(static fn (Redis $redis) => $redis->set($key, $encoded), $key);
		$this->call(fn (Redis $redis) => $redis->sAdd($this->indexKey, $name), $this->indexKey);
		unset($this->layoutChecked[$name]);
	}

	/**
	 * Loads a payload by name; null when the key is absent or does not hold valid JSON.
	 * @param string $name The model name.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @throws InvalidValueException When the name is invalid.
	 * @throws StorageException When Redis refuses the command, or the connection is lost.
	 * @return ?array<string, mixed> The payload, or null.
	 */
	public function load(string $name): ?array
	{
		return $this->readMeta($name);
	}

	/**
	 * Returns whether a payload with the given name is stored.
	 * @param string $name The model name.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @throws InvalidValueException When the name is invalid.
	 * @throws StorageException When Redis refuses the command, or the connection is lost.
	 * @return bool Whether the model is present.
	 */
	public function exists(string $name): bool
	{
		$key = $this->key($name);
		return (bool) $this->call(static fn (Redis $redis) => $redis->exists($key));
	}

	/**
	 * Removes a payload.  Removing a non-existent name is a no-op.
	 *
	 * In per-token mode the model is spread across the metadata key, the category hashes, one
	 * hash per token, and the token set; one Lua script removes all of them, so a trainer
	 * racing the delete cannot leave part of the model behind to resurrect on the next save.
	 * @param string $name The model name.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @throws InvalidValueException When the name is invalid.
	 * @throws StorageException When Redis refuses the command, or the connection is lost.
	 */
	public function delete(string $name): void
	{
		$key = $this->key($name);
		if ($this->mode === self::MODE_TOKEN) {
			$this->requireTokenMode();
			$this->call(fn (Redis $redis) => $redis->eval(self::DELETE_SCRIPT, $this->deleteArguments($name), 7), $key);
			unset($this->layoutChecked[$name]);
			return;
		}
		$this->call(static fn (Redis $redis) => $redis->del($key), $key);
		$this->call(fn (Redis $redis) => $redis->sRem($this->indexKey, $name), $this->indexKey);
	}

	/**
	 * Returns the keys and arguments of {@see DELETE_SCRIPT}, seven keys first.
	 * @param string $name The model name.
	 * @return string[] The keys and arguments.
	 */
	private function deleteArguments(string $name): array
	{
		return [
			$this->key($name),
			$this->categoryDocumentsKey($name),
			$this->categoryTokensKey($name),
			$this->legacyCategoriesKey($name),
			$this->tokenSetKey($name),
			$this->indexKey,
			$this->histogramKey($name),
			$name,
			$this->tokenKeyPrefix($name),
		];
	}

	/**
	 * Returns whether the storage is configured for per-token lookup.
	 * @return bool Whether per-token mode is active.
	 */
	public function getSupportsTokenLookup(): bool
	{
		return $this->mode === self::MODE_TOKEN;
	}

	/**
	 * Returns the storage mode.
	 * @return string Either `payload` or `token`.
	 */
	public function getMode(): string
	{
		return $this->mode;
	}

	/**
	 * Sets the storage mode.
	 *
	 * `payload` (the default) stores the whole model as one JSON string; `token` spreads it
	 * across per-token hashes so a classifier can score a document by reading only that
	 * document's tokens, the model is bounded by Redis rather than by PHP's memory limit, and
	 * many processes may train it at once.  The two are different layouts of the same model —
	 * one is not readable in the other mode, so re-save a model after changing this.
	 * @param string $value Either `payload` or `token`.
	 * @throws InvalidValueException When the value is neither mode.
	 */
	public function setMode(string $value): void
	{
		if ($value !== self::MODE_PAYLOAD && $value !== self::MODE_TOKEN) {
			throw new InvalidValueException('bayesian_storage_mode_invalid', $value);
		}
		$this->mode = $value;
		$this->layoutChecked = [];
	}

	/**
	 * Ensures the storage is in per-token mode, on a client its scripts can work with: they make
	 * up keys and read values themselves, so a client that changes either on the way would leave
	 * the two disagreeing.
	 * @throws InvalidOperationException When the storage is in payload mode, or the client given
	 * to {@see setRedis()} has a key prefix, a serializer or compression.
	 */
	private function requireTokenMode(): void
	{
		if ($this->mode !== self::MODE_TOKEN) {
			throw new InvalidOperationException('bayesian_storage_token_mode_required');
		}
		$redis = $this->redis();
		foreach ([
			'OPT_PREFIX' => [Redis::OPT_PREFIX, ''],
			'OPT_SERIALIZER' => [Redis::OPT_SERIALIZER, Redis::SERIALIZER_NONE],
			'OPT_COMPRESSION' => [Redis::OPT_COMPRESSION, Redis::COMPRESSION_NONE],
		] as $option => [$constant, $none]) {
			if ((string) $redis->getOption($constant) !== (string) $none) {
				throw new InvalidOperationException('bayesian_storage_redis_client_unsupported', $option . ' is set, which the per-token mode cannot work with');
			}
		}
	}

	/**
	 * Checks the layout version of a model once per instance, upgrading a model written by an
	 * earlier release and refusing one written by a later release.
	 *
	 * A model with no metadata but a layout-1 category hash (only a hand-built fixture looks
	 * like that) is upgraded too, so the category read never has to guess at the packing.
	 * @param string $name The model name.
	 * @throws InvalidValueException When the model's layout is newer than this release reads.
	 */
	private function ensureLayout(string $name): void
	{
		if (isset($this->layoutChecked[$name])) {
			return;
		}
		$meta = $this->readMeta($name);
		if ($meta === null) {
			$legacyKey = $this->legacyCategoriesKey($name);
			if (!$this->call(static fn (Redis $redis) => $redis->exists($legacyKey))) {
				return;
			}
			$version = 1;
		} else {
			$version = Payload::int($meta['layoutVersion'] ?? null, 1);
		}
		if ($version > self::TOKEN_LAYOUT_VERSION) {
			throw new InvalidValueException('bayesian_storage_layout_unsupported', $name, (string) $version, (string) self::TOKEN_LAYOUT_VERSION);
		}
		if ($version < self::TOKEN_LAYOUT_VERSION) {
			$this->upgradeLayout($name);
		}
		$this->layoutChecked[$name] = true;
	}

	/**
	 * Brings a layout-1 model to the current layout, in one script.
	 * @param string $name The model name.
	 */
	private function upgradeLayout(string $name): void
	{
		$this->evaluateUnchanged($name, function (?string $raw, string $digest) use ($name): ?array {
			$meta = self::decode($raw);
			if ($meta !== null && Payload::int($meta['layoutVersion'] ?? null, 1) >= self::TOKEN_LAYOUT_VERSION) {
				// Another process has done it.
				return null;
			}
			return [self::UPGRADE_SCRIPT, [
				$this->key($name),
				$this->legacyCategoriesKey($name),
				$this->categoryDocumentsKey($name),
				$this->categoryTokensKey($name),
				$digest,
				$meta === null ? '' : Payload::encodeTokenMeta($meta, self::TOKEN_LAYOUT_VERSION),
			], 4];
		});
	}

	/**
	 * Writes a model in per-token form, replacing whatever was stored under the name.
	 *
	 * The whole write is one Redis transaction, so a model is never left half-replaced.  It
	 * begins with the script that deletes a model, which finds the old one's token hashes as
	 * they are then, along with any a trainer has just added.
	 * @param string $name The model name.
	 * @param array<string, mixed> $meta The model-level state.
	 * @param array<string, array{documentCount:int, totalTokens:int}> $categories The category scalars.
	 * @param array<string, array<string, array{count:int, docCount:int}>> $tokens The per-token statistics.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @throws InvalidValueException When the metadata cannot be JSON-encoded.
	 */
	public function saveTokenModel(string $name, array $meta, array $categories, array $tokens): void
	{
		$this->requireTokenMode();
		$encoded = Payload::encodeTokenMeta($meta, self::TOKEN_LAYOUT_VERSION);
		$metaKey = $this->key($name);
		$documentsKey = $this->categoryDocumentsKey($name);
		$totalsKey = $this->categoryTokensKey($name);
		$tokenSetKey = $this->tokenSetKey($name);
		$histogramKey = $this->histogramKey($name);
		$histogram = TokenHistogram::build($tokens, TokenHistogram::families($meta['histograms'] ?? null));
		$this->call(function (Redis $redis) use ($name, $encoded, $categories, $tokens, $histogram, $metaKey, $documentsKey, $totalsKey, $tokenSetKey, $histogramKey): void {
			$tx = $redis->multi();
			$tx->eval(self::DELETE_SCRIPT, $this->deleteArguments($name), 7);
			$tx->set($metaKey, $encoded);
			$tx->sAdd($this->indexKey, $name);
			foreach ($categories as $category => $stats) {
				$tx->hSet($documentsKey, (string) $category, (string) max(0, (int) $stats['documentCount']));
				$tx->hSet($totalsKey, (string) $category, (string) max(0, (int) $stats['totalTokens']));
			}
			foreach ($tokens as $token => $perCategory) {
				$token = (string) $token;
				$tokenKey = $this->tokenKey($name, $token);
				foreach ($perCategory as $category => $stats) {
					$category = (string) $category;
					$tx->hSet($tokenKey, self::tokenField('c', $category), (string) max(0, (int) $stats['count']));
					$tx->hSet($tokenKey, self::tokenField('d', $category), (string) max(0, (int) $stats['docCount']));
				}
				$tx->sAdd($tokenSetKey, $token);
			}
			foreach ($histogram as $field => $count) {
				$tx->hSet($histogramKey, (string) $field, (string) $count);
			}
			self::execute($tx);
		}, $metaKey);
		$this->layoutChecked[$name] = true;
	}

	/**
	 * Replaces the settings in a stored model's metadata, leaving its counts and what is kept
	 * with them alone.
	 * @param string $name The model name.
	 * @param array<string, mixed> $meta The model-level state.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @throws InvalidValueException When the metadata cannot be JSON-encoded, or the model's
	 * layout is newer than this release reads.
	 * @throws StorageException When Redis refuses the write.
	 * @return bool Whether the model is stored.
	 */
	public function saveTokenMeta(string $name, array $meta): bool
	{
		$this->requireTokenMode();
		$this->ensureLayout($name);
		return $this->updateMeta($name, static fn (array $stored): array => Payload::mergeTokenSettings($stored, $meta));
	}

	/**
	 * Changes a model's metadata as it is now, recounting histogram families in the same step.
	 * @param string $name The model name.
	 * @param callable(array<string, mixed>): array<string, mixed> $change Makes the new metadata of the old.
	 * @param string[] $families The families to recount.
	 * @throws StorageException When Redis refuses the write.
	 * @return bool Whether the model is stored; when it is not, nothing is written.
	 */
	private function updateMeta(string $name, callable $change, array $families = []): bool
	{
		return $this->evaluateUnchanged($name, function (?string $raw, string $digest) use ($name, $change, $families): ?array {
			$stored = self::decode($raw);
			if ($stored === null) {
				return null;
			}
			return [self::META_SCRIPT, [
				$this->key($name),
				$this->tokenSetKey($name),
				$this->histogramKey($name),
				$digest,
				Payload::encodeTokenMeta($change($stored), self::TOKEN_LAYOUT_VERSION),
				implode('', $families),
				$this->tokenKeyPrefix($name),
			], 3];
		});
	}

	/**
	 * Returns a model's model-level state, or null when the name is unknown.
	 *
	 * The document total is the sum of the category document counts and the vocabulary size
	 * the cardinality of the token set, so both reflect every write that has landed.
	 * @param string $name The model name.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @throws InvalidValueException When the model's layout is newer than this release reads.
	 * @return ?array<string, mixed> The metadata, or null.
	 */
	public function loadTokenMeta(string $name): ?array
	{
		$this->requireTokenMode();
		$this->ensureLayout($name);
		$meta = $this->readMeta($name);
		if ($meta === null) {
			return null;
		}
		$total = 0;
		foreach ($this->readHash($this->categoryDocumentsKey($name)) as $count) {
			$total += Payload::count($count, $name, 'document counts');
		}
		$tokenSetKey = $this->tokenSetKey($name);
		$meta['totalDocuments'] = $total;
		$meta['vocabularySize'] = Payload::int($this->call(static fn (Redis $redis) => $redis->sCard($tokenSetKey)));
		$meta['layoutVersion'] = self::TOKEN_LAYOUT_VERSION;
		return $meta;
	}

	/**
	 * Returns a model's per-category scalars, keyed by category name and sorted by it, matching
	 * the SQL backend so both order categories the same way.
	 * @param string $name The model name.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @return array<string, array{documentCount:int, totalTokens:int}> The category scalars.
	 */
	public function loadTokenCategories(string $name): array
	{
		$this->requireTokenMode();
		$this->ensureLayout($name);
		$out = [];
		foreach ($this->readHash($this->categoryDocumentsKey($name)) as $category => $count) {
			$out[(string) $category] = ['documentCount' => Payload::int($count), 'totalTokens' => 0];
		}
		foreach ($this->readHash($this->categoryTokensKey($name)) as $category => $count) {
			$out[(string) $category] ??= ['documentCount' => 0, 'totalTokens' => 0];
			$out[(string) $category]['totalTokens'] = Payload::int($count);
		}
		ksort($out, SORT_STRING);
		return $out;
	}

	/**
	 * Returns the per-category statistics of the given tokens, in one pipelined round trip.
	 *
	 * Redis has no bind-parameter limit, so the whole document goes in one pipeline of
	 * `HGETALL`s rather than being chunked the way the SQL `IN` list is.
	 * @param string $name The model name.
	 * @param string[] $tokens The tokens to fetch.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @return array<string, array<string, array{count:int, docCount:int}>> The statistics.
	 */
	public function loadTokens(string $name, array $tokens): array
	{
		$this->requireTokenMode();
		$unique = array_values(array_unique(array_map('strval', $tokens)));
		if ($unique === []) {
			return [];
		}
		$results = $this->call(function (Redis $redis) use ($name, $unique): array {
			$pipe = $redis->multi(Redis::PIPELINE);
			foreach ($unique as $token) {
				$pipe->hGetAll($this->tokenKey($name, $token));
			}
			return self::execute($pipe);
		});
		$out = [];
		foreach ($unique as $i => $token) {
			$hash = $results[$i] ?? [];
			if (!is_array($hash) || $hash === []) {
				continue;
			}
			$out[$token] = self::parseTokenHash(Payload::map($hash));
		}
		return $out;
	}

	/**
	 * Applies one training document's deltas without rewriting the model.
	 *
	 * The whole write is one Lua script moving the counts by `HINCRBY`, so nothing is read,
	 * added in PHP and written back: two writers training at once both land, in either order.  A
	 * negative delta is accepted and clamped at zero, and a token no document contains any more
	 * leaves the vocabulary, so the model ends as it would have without the document.
	 * @param string $name The model name.
	 * @param string|string[] $category The category the document was filed under, or several.
	 * @param array<string, array{count?:int, docCount?:int}> $tokenDeltas The per-token increments.
	 * @param array<string, mixed> $meta The model-level state of the writer; an empty array
	 * leaves the stored metadata as it is.
	 * @param array{documentCount?:int, totalTokens?:int} $categoryStats Each category's increments.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @throws InvalidValueException When the metadata cannot be JSON-encoded, or the model's
	 * layout is newer than this release reads.
	 * @throws StorageException When Redis refuses the write.
	 */
	public function applyDeltas(string $name, string|array $category, array $tokenDeltas, array $meta, array $categoryStats): void
	{
		$this->requireTokenMode();
		$this->ensureLayout($name);
		$categories = array_values(array_unique(array_map('strval', (array) $category), SORT_STRING));
		$documentDelta = (int) ($categoryStats['documentCount'] ?? 0);
		$tokenDelta = (int) ($categoryStats['totalTokens'] ?? 0);
		$deltas = [];
		foreach ($tokenDeltas as $token => $delta) {
			$deltas[] = (string) $token;
			$deltas[] = (string) (int) ($delta['count'] ?? 0);
			$deltas[] = (string) (int) ($delta['docCount'] ?? 0);
		}
		$documentsKey = $this->categoryDocumentsKey($name);
		$this->evaluateUnchanged($name, function (?string $raw, string $digest) use ($name, $categories, $documentDelta, $tokenDelta, $deltas, $meta, $documentsKey): array {
			$stored = self::decode($raw);
			$counts = $this->call(static fn (Redis $redis) => $redis->hMGet($documentsKey, $categories));
			$found = [];
			$trained = [];
			foreach ($categories as $category) {
				$hasDocuments = is_array($counts) && Payload::int($counts[$category] ?? null) > 0;
				array_push($found, $category, $hasDocuments ? '1' : '0');
				if ($documentDelta > 0) {
					$trained[$category] = !$hasDocuments;
				}
			}
			// The histograms to keep are the ones the metadata names, the writer's or the
			// stored.  When the writer names a family the store does not hold yet, all are
			// recounted after the write rather than moved.
			$kept = TokenHistogram::families($stored['histograms'] ?? null);
			$families = TokenHistogram::families(array_merge($kept, TokenHistogram::families($meta['histograms'] ?? null)));
			$recount = $families !== $kept;
			$merged = Payload::mergeTokenMeta($stored, $meta, $trained);
			return [self::APPLY_SCRIPT, array_merge([
				$this->tokenSetKey($name),
				$this->histogramKey($name),
				$documentsKey,
				$this->categoryTokensKey($name),
				$this->key($name),
				$this->indexKey,
				$name,
				$this->tokenKeyPrefix($name),
				$digest,
				$merged === null ? '' : Payload::encodeTokenMeta($merged, self::TOKEN_LAYOUT_VERSION),
				$recount ? '' : implode('', $families),
				$recount ? implode('', $families) : '',
				(string) $documentDelta,
				(string) $tokenDelta,
				$stored !== null || $documentDelta > 0 ? '1' : '0',
				(string) count($categories),
			], $found, $deltas), 6];
		});
	}

	/**
	 * Returns a model's stored histograms of the given families.
	 * @param string $name The model name.
	 * @param string[] $families The family letters wanted.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @return array<string, array<string, array<int, int>>> The histograms, as family =>
	 * category => value => token count.
	 */
	public function loadTokenHistograms(string $name, array $families): array
	{
		$this->requireTokenMode();
		$families = TokenHistogram::families($families);
		if ($families === []) {
			return [];
		}
		$expanded = TokenHistogram::expand($this->readHash($this->histogramKey($name)));
		return array_intersect_key($expanded, array_fill_keys($families, true));
	}

	/**
	 * Recounts histogram families from the model's token hashes in one atomic script, and adds
	 * them to the families the model's metadata names.  The script walks every token of the
	 * model, so Redis serves nothing else while it runs: it is for migrating a model stored
	 * before histograms existed, or repairing one, not for routine use.
	 * @param string $name The model name.
	 * @param string[] $families The family letters to build.
	 * @throws InvalidOperationException When the storage is not in per-token mode.
	 * @throws InvalidValueException When the model's layout is newer than this release reads.
	 */
	public function rebuildTokenHistograms(string $name, array $families): void
	{
		$this->requireTokenMode();
		$this->ensureLayout($name);
		$meta = $this->readMeta($name);
		if ($meta === null) {
			return;
		}
		$families = TokenHistogram::families(array_merge($families, TokenHistogram::families($meta['histograms'] ?? null)));
		$this->updateMeta($name, static fn (array $stored): array => ['histograms' => $families] + $stored, $families);
	}

	/**
	 * Returns the names of all stored models, in sorted order.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @throws StorageException When Redis refuses the command, or the connection is lost.
	 * @return string[] The model names, in sorted order.
	 */
	public function list(): array
	{
		$members = $this->call(fn (Redis $redis) => $redis->sMembers($this->indexKey));
		$names = [];
		if (is_array($members)) {
			foreach ($members as $member) {
				$names[] = (string) $member;
			}
		}
		sort($names, SORT_STRING);
		return $names;
	}

	/**
	 * Returns the Redis host.
	 * @return string The host.
	 */
	public function getHost(): string
	{
		return $this->host;
	}

	/**
	 * Sets the Redis host.
	 * @param string $value The host.
	 */
	public function setHost(string $value): void
	{
		$this->host = $value;
		$this->redis = null;
	}

	/**
	 * Returns the Redis port.
	 * @return int The port.
	 */
	public function getPort(): int
	{
		return $this->port;
	}

	/**
	 * Sets the Redis port.
	 * @param int $value The port.
	 */
	public function setPort(int $value): void
	{
		$this->port = $value;
		$this->redis = null;
	}

	/**
	 * Returns the connect timeout in seconds.
	 * @return float The timeout.
	 */
	public function getTimeout(): float
	{
		return $this->timeout;
	}

	/**
	 * Sets the connect timeout in seconds.
	 * @param float $value The timeout.
	 */
	public function setTimeout(float $value): void
	{
		$this->timeout = $value;
		$this->redis = null;
	}

	/**
	 * Returns the optional password.
	 * @return ?string The password.
	 */
	public function getPassword(): ?string
	{
		return $this->password;
	}

	/**
	 * Sets the password.
	 * @param ?string $value The password.
	 */
	public function setPassword(#[\SensitiveParameter] ?string $value): void
	{
		$this->password = $value;
		$this->redis = null;
	}

	/**
	 * Returns the database number.
	 * @return int The database number.
	 */
	public function getDatabase(): int
	{
		return $this->database;
	}

	/**
	 * Sets the database number.
	 * @param int $value The database number.
	 */
	public function setDatabase(int $value): void
	{
		$this->database = $value;
		$this->redis = null;
	}

	/**
	 * Returns the key prefix.
	 * @return string The key prefix.
	 */
	public function getKeyPrefix(): string
	{
		return $this->keyPrefix;
	}

	/**
	 * Sets the key prefix.  Set {@see setIndexKey IndexKey} alongside it: the index of model
	 * names is a key of its own and does not follow the prefix.
	 * @param string $value The key prefix.
	 */
	public function setKeyPrefix(string $value): void
	{
		$this->keyPrefix = $value;
		$this->layoutChecked = [];
	}

	/**
	 * Returns the index set key.
	 * @return string The index key.
	 */
	public function getIndexKey(): string
	{
		return $this->indexKey;
	}

	/**
	 * Sets the index set key.
	 * @param string $value The index key.
	 */
	public function setIndexKey(string $value): void
	{
		$this->indexKey = $value;
	}

	/**
	 * Sets the Redis connection directly (bypasses host/port-based construction).  The per-token
	 * mode refuses a client with a key prefix, a serializer or compression.
	 * @param Redis $redis The connection.
	 */
	public function setRedis(Redis $redis): void
	{
		$this->redis = $redis;
		$this->layoutChecked = [];
	}

	/**
	 * Returns the active Redis connection, opening it lazily if needed.
	 * @throws ConfigurationException When the connection cannot be established.
	 * @return Redis The connection.
	 */
	public function getRedis(): Redis
	{
		return $this->redis();
	}
}
