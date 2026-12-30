<?php

namespace Belisoful\Bayesian\Test\Support;

use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Storage\RedisStorage;
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;
use PHPUnit\Framework\TestCase;

/**
 * The databases and the Redis server the storage tests run on.
 *
 * A test whose backend is missing skips.  With `BAYESIAN_REQUIRE_BACKENDS` set it fails
 * instead, so a green CI run means every backend was used.
 *
 * | Variable | Meaning |
 * |---|---|
 * | `BAYESIAN_MYSQL_DSN`, `_USER`, `_PASSWORD` | the MySQL database |
 * | `BAYESIAN_PGSQL_DSN`, `_USER`, `_PASSWORD` | the PostgreSQL database |
 * | `BAYESIAN_REDIS_PORT` | the Redis port on 127.0.0.1, 6379 when not set |
 * | `BAYESIAN_PDO_EMULATE` | `1` or `0` sets `PDO::ATTR_EMULATE_PREPARES`; the driver's own default when not set |
 */
final class Backends
{
	/** Every table suffix of a per-token model. */
	private const SUFFIXES = ['', '_tokens', '_categories', '_vocab', '_counters', '_hist', '_journal', '_folded'];

	/**
	 * Skips the test when a backend is unavailable, or fails it when backends are required.
	 * @param TestCase $test
	 * @param bool $available
	 * @param string $reason
	 */
	public static function requireBackend(TestCase $test, bool $available, string $reason): void
	{
		if ($available) {
			return;
		}
		if (self::environment('BAYESIAN_REQUIRE_BACKENDS', '0') !== '0') {
			$test::fail('Required backend is unavailable: ' . $reason);
		}
		$test::markTestSkipped($reason);
	}

	public static function environment(string $name, string $default = ''): string
	{
		$value = getenv($name);
		return $value === false || $value === '' ? $default : $value;
	}

	/**
	 * Describes a database for {@see connect()}, in this process or in a worker.
	 * @param string $file The database file, for SQLite.
	 * @param TestCase $test
	 * @param string $driver
	 * @return array{dsn: string, user: string, password: string}
	 */
	public static function describe(TestCase $test, string $driver, string $file): array
	{
		self::requireBackend($test, extension_loaded('pdo') && in_array($driver, \PDO::getAvailableDrivers(), true), "pdo_{$driver} is not available");
		if ($driver === 'sqlite') {
			return ['dsn' => 'sqlite:' . $file, 'user' => '', 'password' => ''];
		}
		$prefix = 'BAYESIAN_' . strtoupper($driver);
		$dsn = self::environment($prefix . '_DSN');
		self::requireBackend($test, $dsn !== '', $prefix . '_DSN is not configured');
		return ['dsn' => $dsn, 'user' => self::environment($prefix . '_USER'), 'password' => self::environment($prefix . '_PASSWORD')];
	}

	/**
	 * @param array{dsn: string, user: string, password: string} $database
	 */
	public static function connect(array $database): PdoConnection
	{
		$emulate = self::environment('BAYESIAN_PDO_EMULATE');
		$options = $emulate === '' ? [] : [\PDO::ATTR_EMULATE_PREPARES => $emulate === '1'];
		return new PdoConnection($database['dsn'], $database['user'], $database['password'], $options);
	}

	public static function redisPort(): int
	{
		return (int) self::environment('BAYESIAN_REDIS_PORT', '6379');
	}

	public static function dropTables(SqlStorage $storage): void
	{
		foreach (self::SUFFIXES as $suffix) {
			$storage->getConnection()->execute('DROP TABLE IF EXISTS ' . $storage->getTable() . $suffix);
		}
	}

	/**
	 * Opens the storage a worker's description names.
	 * @param array<string, mixed> $config
	 */
	public static function open(array $config): RedisStorage|SqlStorage
	{
		if (($config['backend'] ?? '') === 'redis') {
			$storage = new RedisStorage();
			$storage->setPort(self::redisPort());
			$storage->setKeyPrefix($config['prefix']);
			$storage->setIndexKey($config['index']);
		} else {
			$storage = new SqlStorage(self::connect($config));
			$storage->setTable($config['table']);
		}
		$storage->setMode('token');
		return $storage;
	}

	/** @return class-string<NaiveBayesClassifier> */
	public static function classifierClass(string $class): string
	{
		if (!is_a($class, NaiveBayesClassifier::class, true)) {
			throw new \InvalidArgumentException("not a classifier class: {$class}");
		}
		return $class;
	}
}
