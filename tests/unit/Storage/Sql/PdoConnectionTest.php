<?php

namespace Belisoful\Bayesian\Test\Unit\Storage\Sql;

use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\StorageException;
use Belisoful\Bayesian\Storage\Sql\PdoConnection;
use Belisoful\Bayesian\Test\Support\Backends;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

class PdoConnectionTest extends TestCase
{
	protected function setUp(): void
	{
		Backends::requireBackend($this, extension_loaded('pdo_sqlite'), 'pdo_sqlite not available');
	}

	public static function errorModes(): array
	{
		return ['silent' => [\PDO::ERRMODE_SILENT], 'exception' => [\PDO::ERRMODE_EXCEPTION]];
	}

	private function connection(int $mode = \PDO::ERRMODE_EXCEPTION): PdoConnection
	{
		$connection = new PdoConnection(new \PDO('sqlite::memory:', null, null, [\PDO::ATTR_ERRMODE => $mode]));
		$connection->execute('CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)');
		return $connection;
	}

	public function testStatementsRowsAndCounts(): void
	{
		$connection = $this->connection();
		self::assertSame('sqlite', $connection->getDriver());
		self::assertSame(2, $connection->execute('INSERT INTO t (id, name) VALUES (:a, :x), (:b, :y)', [':a' => 1, ':x' => 'one', ':b' => 2, ':y' => 'two']));
		self::assertSame([['name' => 'two']], $connection->query('SELECT name FROM t WHERE id = :id', [':id' => 2]));
		self::assertSame([], $connection->query('SELECT name FROM t WHERE id = :id', [':id' => 3]));
	}

	#[DataProvider('errorModes')]
	public function testAFailureThrowsInEveryErrorMode(int $mode): void
	{
		$connection = $this->connection($mode);
		$connection->execute('INSERT INTO t (id) VALUES (1)');
		foreach (['INSERT INTO t (id) VALUES (1)' => 'SQLSTATE[23000]', 'SELECT nonsense FROM nowhere' => 'SQLSTATE[HY000]'] as $sql => $state) {
			try {
				$connection->execute($sql);
				self::fail('expected exception');
			} catch (StorageException $e) {
				self::assertSame('bayesian_storage_statement_failed', $e->getErrorCode());
				self::assertStringContainsString($state, $e->getMessage());
			}
		}
	}

	public function testADsnIsOpenedAtTheFirstStatement(): void
	{
		$connection = new PdoConnection('sqlite:/no/such/directory/models.sqlite');
		self::assertFalse($connection->inTransaction());
		try {
			$connection->query('SELECT 1');
			self::fail('expected exception');
		} catch (ConfigurationException $e) {
			self::assertSame('bayesian_storage_pdo_connect_failed', $e->getErrorCode());
			self::assertNull($e->getPrevious(), 'its trace would hold the DSN');
		}
	}

	public function testTheMissingExtensionIsNamed(): void
	{
		$this->expectException(ConfigurationException::class);
		$this->expectExceptionMessage('ext-pdo');
		new class ('sqlite::memory:') extends PdoConnection {
			protected function hasPdo(): bool
			{
				return false;
			}
		};
	}

	public function testCommitKeepsAndRollBackDiscards(): void
	{
		$connection = $this->connection();
		$connection->begin();
		self::assertTrue($connection->inTransaction());
		$connection->execute('INSERT INTO t (id) VALUES (1)');
		$connection->commit();
		self::assertFalse($connection->inTransaction());
		$connection->begin();
		$connection->execute('INSERT INTO t (id) VALUES (2)');
		$connection->rollBack();
		self::assertFalse($connection->inTransaction());
		self::assertCount(1, $connection->query('SELECT id FROM t'));
	}

	public function testARefusedCommitLeavesTheTransactionToBeEnded(): void
	{
		// PDO forgets the transaction when the commit fails; the work was not saved, and the
		// storage has to be able to tell that from a commit that took effect.
		$pdo = new class ('sqlite::memory:') extends \PDO {
			public function commit(): bool
			{
				parent::rollBack();
				throw new \PDOException('SQLSTATE[40001]: Serialization failure');
			}
		};
		$connection = new PdoConnection($pdo);
		$connection->begin();
		try {
			$connection->commit();
			self::fail('expected exception');
		} catch (StorageException $e) {
			self::assertStringContainsString('SQLSTATE[40001]', $e->getMessage());
		}
		self::assertFalse($pdo->inTransaction());
		self::assertTrue($connection->inTransaction());
		$connection->rollBack();
		self::assertFalse($connection->inTransaction());
	}

	public function testATransactionOfTheApplicationIsNotJoined(): void
	{
		$pdo = new \PDO('sqlite::memory:');
		$pdo->beginTransaction();
		$connection = new PdoConnection($pdo);
		self::assertFalse($connection->inTransaction());
		try {
			$connection->begin();
			self::fail('expected exception');
		} catch (StorageException $e) {
			self::assertFalse($connection->inTransaction());
		}
		self::assertTrue($pdo->inTransaction(), "the application's transaction is left alone");
	}

	public function testCredentialsAreNotShown(): void
	{
		$connection = new PdoConnection('mysql:host=127.0.0.1;port=1;password=dsnsecret', 'user', 'argsecret');
		self::assertStringNotContainsString('secret', print_r($connection, true));
		self::assertStringContainsString('mysql', print_r($connection, true));
	}

	public function testColumnNamesDoNotFollowTheCaseOfThePdo(): void
	{
		$pdo = new \PDO('sqlite::memory:');
		$pdo->setAttribute(\PDO::ATTR_CASE, \PDO::CASE_UPPER);
		self::assertSame([['a' => 1]], (new PdoConnection($pdo))->query('SELECT 1 AS a'));
	}
}
