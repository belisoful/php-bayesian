<?php

namespace Belisoful\Bayesian\Test\Unit\Storage;

use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Exception\StorageException;
use Belisoful\Bayesian\Storage\Sql\ConnectionInterface;
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Storage\SqlStorage;
use Belisoful\Bayesian\Test\Support\Backends;
use Belisoful\Bayesian\Test\Support\ObservedConnection;
use PDO;
use PHPUnit\Framework\TestCase;

class SqlStorageTest extends TestCase
{
	protected function setUp(): void
	{
		Backends::requireBackend($this, extension_loaded('pdo'), 'pdo extension not available');
		Backends::requireBackend(
			$this,
			in_array('sqlite', PDO::getAvailableDrivers(), true),
			'pdo_sqlite driver not available'
		);
	}

	private function newStorage(): SqlStorage
	{
		$storage = new SqlStorage(new PdoConnection('sqlite::memory:'));
		return $storage;
	}

	public function testSaveAndLoadRoundTrip()
	{
		$storage = $this->newStorage();
		$storage->save('model', ['spam' => 42, 'ham' => 10]);
		self::assertTrue($storage->exists('model'));
		self::assertSame(['spam' => 42, 'ham' => 10], $storage->load('model'));
	}

	public function testSaveOverwritesPrevious()
	{
		$storage = $this->newStorage();
		$storage->save('model', ['a' => 1]);
		$storage->save('model', ['a' => 2]);
		self::assertSame(['a' => 2], $storage->load('model'));
	}

	public function testLoadReturnsNullForMissing()
	{
		$storage = $this->newStorage();
		self::assertNull($storage->load('nope'));
	}

	public function testExistsReturnsFalseForMissing()
	{
		$storage = $this->newStorage();
		self::assertFalse($storage->exists('nope'));
	}

	public function testDeleteRemovesModel()
	{
		$storage = $this->newStorage();
		$storage->save('model', ['a' => 1]);
		$storage->delete('model');
		self::assertFalse($storage->exists('model'));
	}

	public function testListReturnsAllModelNames()
	{
		$storage = $this->newStorage();
		$storage->save('a', []);
		$storage->save('b', []);
		$storage->save('c', []);
		self::assertSame(['a', 'b', 'c'], $storage->list());
	}

	public function testListSortsRatherThanReturningInsertionOrder()
	{
		// ORDER BY name ASC, not row order: saving out of order must still come back sorted.
		$storage = $this->newStorage();
		$storage->save('zeta', []);
		$storage->save('alpha', []);
		$storage->save('mid', []);
		self::assertSame(['alpha', 'mid', 'zeta'], $storage->list());
	}

	public function testCustomTableName()
	{
		$storage = $this->newStorage();
		$storage->setTable('custom_models');
		$storage->save('model', ['x' => 1]);
		self::assertTrue($storage->exists('model'));
	}

	public function testAnotherConnectionIsAnotherDatabase()
	{
		$storage = $this->newStorage();
		$storage->save('model', ['a' => 1]);
		$storage->setConnection(new PdoConnection('sqlite::memory:'));
		self::assertFalse($storage->exists('model'));
	}

	public function testLoadCorruptJsonReturnsNull()
	{
		$storage = $this->newStorage();
		$storage->save('bad', ['x' => 1]);
		// Corrupt the stored payload directly in the storage's own table.
		$connection = $storage->getConnection();
		$connection->execute('UPDATE ' . $storage->getTable() . ' SET payload = :payload WHERE name = :name', [':payload' => 'not-json', ':name' => 'bad']);
		self::assertNull($storage->load('bad'));
	}

	public function testAPdoIsTakenAsItIs()
	{
		$pdo = new PDO('sqlite::memory:');
		$storage = new SqlStorage($pdo);
		$storage->save('model', ['a' => 1]);
		self::assertSame(['a' => 1], $storage->load('model'));
		self::assertSame(1, (int) $pdo->query('SELECT COUNT(*) FROM bayesian_models')->fetchColumn());
	}

	public function testAStorageWithoutAConnectionSaysSo()
	{
		$storage = new SqlStorage();
		try {
			$storage->load('m');
			self::fail('expected exception');
		} catch (ConfigurationException $e) {
			self::assertSame('bayesian_storage_connection_required', $e->getErrorCode());
		}
	}

	public function testAnUnknownDriverIsRefused()
	{
		$connection = $this->createStub(ConnectionInterface::class);
		$connection->method('getDriver')->willReturn('oci');
		try {
			(new SqlStorage($connection))->load('m');
			self::fail('expected exception');
		} catch (ConfigurationException $e) {
			self::assertSame('bayesian_storage_driver_unsupported', $e->getErrorCode());
			self::assertSame(['oci'], $e->getArguments());
		}
	}

	public function testSetTableRejectsInjectionAttempt()
	{
		$storage = $this->newStorage();
		$this->expectException(InvalidValueException::class);
		$storage->setTable('models; DROP TABLE users');
	}

	public function testSetTableAcceptsPlainIdentifier()
	{
		$storage = $this->newStorage();
		$storage->setTable('custom_models_2');
		self::assertSame('custom_models_2', $storage->getTable());
	}

	public function testSaveWithInvalidUtf8PayloadThrowsAndLeavesNoRow()
	{
		$storage = $this->newStorage();
		try {
			$storage->save('bad', ['token' => "caf\xE9"]);
			self::fail('expected exception');
		} catch (InvalidValueException $e) {
			self::assertSame('bayesian_storage_encode_failed', $e->getErrorCode());
		}
		self::assertFalse($storage->exists('bad'));
		self::assertSame([], $storage->list());
	}

	public function testCreateTableSqlForMysql()
	{
		$storage = $this->newStorage();
		$sql = $storage->getCreateTableSql('mysql');
		self::assertStringContainsString('CREATE TABLE IF NOT EXISTS bayesian_models', $sql);
		self::assertStringContainsString('VARBINARY(764)', $sql);
		self::assertStringContainsString('LONGTEXT', $sql);
		self::assertStringContainsString('BIGINT', $sql);
	}

	public function testCreateTableSqlForSqlite()
	{
		$storage = $this->newStorage();
		$sql = $storage->getCreateTableSql('sqlite');
		self::assertStringContainsString('CREATE TABLE IF NOT EXISTS bayesian_models', $sql);
		self::assertStringContainsString('TEXT', $sql);
		self::assertStringNotContainsString('LONGTEXT', $sql);
	}

	public function testCreateTableSqlForPgsql()
	{
		$storage = $this->newStorage();
		$sql = $storage->getCreateTableSql('pgsql');
		self::assertStringContainsString('BIGINT', $sql);
		self::assertStringContainsString('VARCHAR(191)', $sql);
		self::assertStringNotContainsString('LONGTEXT', $sql);
	}

	public function testCreateTableSqlUsesConfiguredTable()
	{
		$storage = $this->newStorage();
		$storage->setTable('my_models');
		self::assertStringStartsWith('CREATE TABLE IF NOT EXISTS my_models (', $storage->getCreateTableSql('sqlite'));
	}

	public function testAutoCreateTableDefaultsToTrue()
	{
		$storage = $this->newStorage();
		self::assertTrue($storage->getAutoCreateTable());
		$storage->setAutoCreateTable(false);
		self::assertFalse($storage->getAutoCreateTable());
	}

	public function testLoadWithoutAutoCreateTableThrowsOnFreshDatabase()
	{
		$storage = $this->newStorage();
		$storage->setAutoCreateTable(false);
		$this->expectException(StorageException::class);
		$storage->load('anything');
	}

	public function testAutoCreateTableIssuesCreateOnlyOnce()
	{
		$connection = new ObservedConnection('sqlite::memory:');
		$storage = new SqlStorage($connection);
		$storage->save('a', ['x' => 1]);
		$storage->save('b', ['y' => 2]);
		self::assertSame(['x' => 1], $storage->load('a'));
		self::assertTrue($storage->exists('b'));
		self::assertSame(['a', 'b'], $storage->list());
		$storage->delete('a');
		$creates = array_values(array_filter($connection->statements, static fn (string $sql): bool => str_starts_with($sql, 'CREATE TABLE')));
		self::assertCount(1, $creates, 'CREATE TABLE is issued once per connection');
		self::assertGreaterThan(5, count($connection->statements));
	}

	public function testTableIsEnsuredAgainOnNewConnection()
	{
		// The table has been ensured on the first connection; a fresh connection needs it created again, so with autoCreate off it is missing.
		$storage = $this->newStorage();
		$storage->save('a', ['x' => 1]);
		$storage->setAutoCreateTable(false);
		self::assertSame(['x' => 1], $storage->load('a'), 'the ensured connection keeps working');
		$storage->setConnection(new PdoConnection('sqlite::memory:'));
		$this->expectException(StorageException::class);
		$storage->list();
	}

	public function testDeleteRemovesARowAndIsANoOpOtherwise()
	{
		$storage = $this->newStorage();
		$storage->save('m', ['a' => 1]);
		self::assertTrue($storage->exists('m'));
		$storage->delete('m');
		self::assertFalse($storage->exists('m'));
		self::assertNull($storage->load('m'));
		$storage->delete('m');
		self::assertSame([], $storage->list());
	}

	private function serverStorage(string $driver): SqlStorage
	{
		$storage = new SqlStorage(Backends::connect(Backends::describe($this, $driver, '')));
		$storage->setTable('bayes_t' . str_replace('.', '', uniqid('', true)));
		$this->serverTables[] = $storage;
		return $storage;
	}

	/** @var SqlStorage[] Storages whose tables must be dropped after the test. */
	private array $serverTables = [];

	protected function tearDown(): void
	{
		foreach ($this->serverTables as $storage) {
			try {
				$storage->getConnection()->execute('DROP TABLE IF EXISTS ' . $storage->getTable());
			} catch (\Exception $e) {
				// The table may never have been created; nothing to clean up.
			}
		}
		$this->serverTables = [];
	}

	/**
	 * Exercises a real server round-trip: the driver-aware DDL must create a usable table, the
	 * upsert must replace an existing row, and the payload column must hold a model far larger
	 * than the 64 KB a plain `TEXT` column allows on MySQL.
	 * @param SqlStorage $storage
	 */
	private function assertServerRoundTrip(SqlStorage $storage): void
	{
		$storage->save('model', ['a' => 1]);
		self::assertTrue($storage->exists('model'));
		self::assertSame(['a' => 1], $storage->load('model'));

		// Upsert: the same name is replaced, not duplicated.
		$storage->save('model', ['a' => 2]);
		self::assertSame(['a' => 2], $storage->load('model'));
		self::assertSame(['model'], $storage->list());

		// A realistic vocabulary is well over 64 KB of JSON.
		$big = [];
		for ($i = 0; $i < 20000; $i++) {
			$big['token' . $i] = $i;
		}
		$storage->save('big', $big);
		$loaded = $storage->load('big');
		self::assertIsArray($loaded);
		self::assertCount(20000, $loaded);
		self::assertSame(19999, $loaded['token19999']);

		$storage->delete('model');
		self::assertFalse($storage->exists('model'));
		self::assertSame(['big'], $storage->list());
	}

	public function testMySqlRoundTrip()
	{
		$this->assertServerRoundTrip(
			$this->serverStorage('mysql')
		);
	}

	public function testPostgresRoundTrip()
	{
		$this->assertServerRoundTrip(
			$this->serverStorage('pgsql')
		);
	}

	public function testATableNameEndsAtItsEnd()
	{
		$this->expectException(InvalidValueException::class);
		$this->newStorage()->setTable("models\n");
	}
}
