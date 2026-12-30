<?php

namespace Belisoful\Bayesian\Test\Unit\Storage;

use Belisoful\Bayesian\Classifier\NaiveBayesClassifier;
use Belisoful\Bayesian\Exception\InvalidOperationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Exception\StorageException;
use Belisoful\Bayesian\Storage\RedisStorage;
use Belisoful\Bayesian\Test\Support\Backends;
use Belisoful\Bayesian\Test\Support\InterposedRedis;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\Attributes\RequiresPhpExtension;
use PHPUnit\Framework\TestCase;

/**
 * What Redis refuses, and what other processes do in between, never passes for success.
 */
#[RequiresPhpExtension('redis')]
class RedisFailureTest extends TestCase
{
	private string $prefix = '';

	private ?\Redis $redis = null;

	/** @var string[] The users to remove from the server. */
	private array $users = [];

	protected function setUp(): void
	{
		$this->prefix = 'failure' . str_replace('.', '', uniqid('', true)) . ':';
		try {
			$this->redis = $this->client();
		} catch (\RedisException $e) {
			Backends::requireBackend($this, false, 'No reachable Redis: ' . $e->getMessage());
		}
	}

	protected function tearDown(): void
	{
		foreach ($this->redis?->keys($this->prefix . '*') ?: [] as $key) {
			$this->redis?->del($key);
		}
		foreach ($this->users as $user) {
			$this->redis?->rawCommand('ACL', 'DELUSER', $user);
		}
	}

	/**
	 * @template T of \Redis
	 * @param class-string<T> $class
	 * @return T
	 */
	private function client(string $class = \Redis::class): \Redis
	{
		$client = new $class();
		$client->connect('127.0.0.1', Backends::redisPort(), 0.5);
		return $client;
	}

	private function storage(?\Redis $client = null, string $mode = RedisStorage::MODE_TOKEN): RedisStorage
	{
		$storage = new RedisStorage();
		$storage->setKeyPrefix($this->prefix . 'model:');
		$storage->setIndexKey($this->prefix . 'models');
		$storage->setRedis($client ?? $this->client());
		$storage->setMode($mode);
		return $storage;
	}

	/** A client that may do everything but the given commands. */
	private function restricted(string ...$commands): \Redis
	{
		$user = strtr($this->prefix, ':', 'u') . count($this->users);
		$this->users[] = $user;
		$client = $this->client();
		if ($client->rawCommand('ACL', 'SETUSER', $user, 'on', 'nopass', '~*', '&*', '+@all', ...array_map(static fn (string $c) => '-' . $c, $commands)) === false) {
			self::markTestSkipped('The Redis server has no users');
		}
		self::assertTrue($client->auth([$user, 'any']));
		return $client;
	}

	private function model(RedisStorage $storage, string $name = 'm'): NaiveBayesClassifier
	{
		$classifier = new NaiveBayesClassifier();
		$classifier->setStorage($storage);
		$classifier->setName($name);
		$classifier->trainOne('spam', 'cheap pills');
		$classifier->trainOne('ham', 'team meeting');
		$classifier->save();
		$classifier->load($name);
		return $classifier;
	}

	private function assertRefused(callable $call, string $code): void
	{
		try {
			$call();
			self::fail('expected exception');
		} catch (StorageException $e) {
			self::assertSame($code, $e->getErrorCode());
			self::assertStringContainsString('NOPERM', $e->getMessage());
		}
	}

	public function testARefusedReadIsNotAModelThatDoesNotExist(): void
	{
		$this->model($this->storage());
		$code = 'bayesian_storage_redis_read_failed';
		$storage = $this->storage($this->restricted('get', 'hgetall', 'smembers', 'exists'));
		$this->assertRefused(fn () => $storage->loadTokenMeta('m'), $code);
		$this->assertRefused(fn () => $storage->loadTokens('m', ['cheap']), $code);
		$this->assertRefused(fn () => $storage->exists('m'), $code);
		$this->assertRefused(fn () => $storage->list(), $code);
		$payload = $this->storage($this->restricted('get'), RedisStorage::MODE_PAYLOAD);
		$this->assertRefused(fn () => $payload->load('m'), $code);
	}

	public function testARefusedWriteIsReportedAndTheClientStaysUsable(): void
	{
		$own = $this->storage();
		$this->model($own);
		$code = 'bayesian_storage_redis_write_failed';
		$client = $this->restricted('eval', 'set', 'del');
		$storage = $this->storage($client);
		$classifier = new NaiveBayesClassifier();
		$classifier->setStorage($storage);
		$classifier->load('m');
		$this->assertRefused(fn () => $classifier->trainOne('spam', 'more'), $code);
		$this->assertRefused(fn () => $classifier->save(), $code);
		$this->assertRefused(fn () => $storage->delete('m'), $code);
		$fresh = new NaiveBayesClassifier();
		$fresh->setStorage($storage);
		$fresh->setName('m');
		$fresh->trainOne('x', 'y');
		$this->assertRefused(fn () => $fresh->save(), $code);
		self::assertSame(\Redis::ATOMIC, $client->getMode());
		self::assertSame(['m'], $storage->list());
		self::assertSame(2, $own->loadTokenMeta('m')['totalDocuments'] ?? null, 'nothing was written');
		$this->assertRefused(fn () => $this->storage($client, RedisStorage::MODE_PAYLOAD)->save('p', ['a' => 1]), $code);
	}

	public function testAWriteThatFailsMidwayLeavesNothing(): void
	{
		$storage = $this->storage();
		$classifier = $this->model($storage);
		self::assertNotNull($this->redis);
		$this->redis->set($this->prefix . 'model:m:__t:zzz', 'not a hash');
		try {
			$classifier->trainOne('spam', 'aaa zzz');
			self::fail('expected exception');
		} catch (StorageException $e) {
			self::assertSame('bayesian_storage_redis_write_failed', $e->getErrorCode());
		}
		self::assertSame(2, $storage->loadTokenMeta('m')['totalDocuments'] ?? null);
	}

	/** @return array<string, array{0: int, 1: int|string}> */
	public static function options(): array
	{
		return extension_loaded('redis')
			? ['prefix' => [\Redis::OPT_PREFIX, 'app:'], 'serializer' => [\Redis::OPT_SERIALIZER, \Redis::SERIALIZER_PHP]]
			: ['none' => [0, 0]];
	}

	#[DataProvider('options')]
	public function testAClientThatChangesKeysOrValuesIsRefused(int $option, int|string $value): void
	{
		$client = $this->client();
		$client->setOption($option, $value);
		$storage = $this->storage($client);
		foreach ([fn () => $storage->loadTokenMeta('m'), fn () => $storage->delete('m')] as $call) {
			try {
				$call();
				self::fail('expected exception');
			} catch (InvalidOperationException $e) {
				self::assertSame('bayesian_storage_redis_client_unsupported', $e->getErrorCode());
			}
		}
		$payload = $this->storage($client, RedisStorage::MODE_PAYLOAD);
		$payload->save('p', ['a' => 1]);
		self::assertSame(['a' => 1], $payload->load('p'));
		$payload->delete('p');
		self::assertSame([], $payload->list());
	}

	public function testAClientInsideATransactionIsRefusedAndLeftInIt(): void
	{
		$client = $this->client();
		$storage = $this->storage($client);
		$client->multi();
		try {
			$storage->exists('m');
			self::fail('expected exception');
		} catch (InvalidOperationException $e) {
			self::assertSame('bayesian_storage_redis_client_unsupported', $e->getErrorCode());
		}
		self::assertSame(\Redis::MULTI, $client->getMode());
		$client->discard();
	}

	public function testAModelCannotTakeTheKeyOfTheIndex(): void
	{
		foreach ([RedisStorage::MODE_PAYLOAD, RedisStorage::MODE_TOKEN] as $mode) {
			$storage = $this->storage(null, $mode);
			$storage->setKeyPrefix($this->prefix);
			foreach ([fn () => $storage->save('models', ['a' => 1]), fn () => $storage->delete('models'), fn () => $storage->load('models')] as $call) {
				try {
					$call();
					self::fail('expected exception');
				} catch (InvalidValueException $e) {
					self::assertSame('bayesian_storage_name_invalid', $e->getErrorCode());
				}
			}
		}
	}

	public function testATrainerInTheMiddleOfASaveLeavesNoGhost(): void
	{
		$other = $this->model($this->storage());
		$client = $this->client(InterposedRedis::class);
		$storage = $this->storage($client);
		$classifier = new NaiveBayesClassifier();
		$classifier->setStorage($storage);
		$classifier->setName('m');
		$classifier->trainOne('new', 'model');
		$client->beforeExec = static fn () => $other->trainOne('spam', 'ghost');
		$classifier->save();
		self::assertSame([], $storage->loadTokens('m', ['ghost', 'cheap']));
		self::assertSame(['new'], array_keys($storage->loadTokenCategories('m')));
	}

	public function testATrainingWriteStartsAgainWhenTheSettingsChange(): void
	{
		$other = $this->model($this->storage());
		$client = $this->client(InterposedRedis::class);
		$storage = $this->storage($client);
		$classifier = new NaiveBayesClassifier();
		$classifier->setStorage($storage);
		$classifier->load('m');
		$client->scripts = 0;
		$client->beforeScript = static function () use ($other): void {
			$other->setAlpha(0.25);
			$other->save();
			$other->trainOne('third', 'cheap');
		};
		$classifier->trainOne('fourth', 'cheap');
		self::assertSame(2, $client->scripts);
		$meta = $storage->loadTokenMeta('m');
		self::assertNotNull($meta);
		self::assertEquals(0.25, $meta['alpha']);
		self::assertSame(['spam', 'ham', 'third', 'fourth'], $meta['categoryOrder']);
		self::assertSame(4, $meta['totalDocuments']);
		self::assertSame(1, $storage->loadTokens('m', ['cheap'])['cheap']['fourth']['count']);
	}

	public function testTwoProcessesUpgradingAModelLoseNoDocument(): void
	{
		self::assertNotNull($this->redis);
		$key = $this->prefix . 'model:old';
		$this->redis->set($key, (string) json_encode(['kind' => 'naive-bayes', 'alpha' => 1, 'totalDocuments' => 10, 'vocabularySize' => 1, 'tokenMode' => true]));
		$this->redis->hSet($key . ':__cat', 'spam', '10:12');
		$this->redis->hSet($key . ':__cat', 'odd', '5');
		$this->redis->sAdd($key . ':__toks', 'cheap');
		$this->redis->hMSet($key . ':__t:cheap', ['cspam' => 12, 'dspam' => 10]);
		$client = $this->client(InterposedRedis::class);
		$client->beforeScript = function (): void {
			$other = new NaiveBayesClassifier();
			$other->setStorage($this->storage());
			$other->load('old');
			$other->trainOne('spam', 'cheap');
		};
		$storage = $this->storage($client);
		$storage->loadTokenMeta('old');
		self::assertSame(
			['odd' => ['documentCount' => 5, 'totalTokens' => 0], 'spam' => ['documentCount' => 11, 'totalTokens' => 13]],
			$storage->loadTokenCategories('old')
		);
		self::assertSame(['count' => 13, 'docCount' => 11], $storage->loadTokens('old', ['cheap'])['cheap']['spam']);
	}

	public function testThePasswordIsNotShown(): void
	{
		$storage = new RedisStorage();
		$storage->setPassword('hunter2');
		self::assertStringNotContainsString('hunter2', print_r($storage, true));
	}
}
