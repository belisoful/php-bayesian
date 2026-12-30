<?php

/**
 * PdoConnection class file.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @link https://github.com/belisoful/php-bayesian
 * @license https://github.com/belisoful/php-bayesian/blob/main/LICENSE
 */

namespace Belisoful\Bayesian\Storage\Sql;

use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\StorageException;

/**
 * PdoConnection class.
 *
 * A {@see ConnectionInterface} over PDO: one the application already has, or a DSN that is
 * opened at the first statement.
 *
 * ```php
 * $storage = new SqlStorage(new PdoConnection('mysql:host=localhost;dbname=app', 'user', 'secret'));
 * ```
 *
 * A PDO handed in keeps its attributes.  Its error mode does not matter: a statement that fails
 * throws in every mode.
 *
 * @author Brad Anderson <belisoful@icloud.com>
 * @since 0.1.0
 */
class PdoConnection implements ConnectionInterface
{
	/** @var ?\PDO The connection, once open. */
	private ?\PDO $pdo = null;

	/** @var string The DSN to open; empty for a connection that was handed in. */
	private string $dsn = '';

	/** @var bool Whether a transaction is to be ended. */
	private bool $active = false;

	/**
	 * @param \PDO|string $connection A connection, or the DSN of one to open when it is needed.
	 * @param ?string $username The user, for a DSN.
	 * @param ?string $password The password, for a DSN.
	 * @param array<int, mixed> $options The PDO options, for a DSN.
	 * @throws ConfigurationException When ext-pdo is missing.
	 */
	public function __construct(#[\SensitiveParameter] \PDO|string $connection, private ?string $username = null, #[\SensitiveParameter] private ?string $password = null, private array $options = [])
	{
		if ($connection instanceof \PDO) {
			$this->pdo = $connection;
			return;
		}
		if (!$this->hasPdo()) {
			throw new ConfigurationException('bayesian_storage_pdo_missing');
		}
		$this->dsn = $connection;
	}

	/**
	 * Leaves the credentials out of what `var_dump()`, `print_r()` and error pages show.
	 * @return array<string, mixed> The state to show.
	 */
	public function __debugInfo(): array
	{
		return ['driver' => strstr($this->dsn, ':', true) ?: null, 'open' => $this->pdo !== null, 'active' => $this->active];
	}

	/**
	 * @return bool Whether PHP has the pdo extension.
	 */
	protected function hasPdo(): bool
	{
		return extension_loaded('pdo');
	}

	/**
	 * Returns the PDO connection, opening it when it is not open.
	 * @throws ConfigurationException When it cannot be opened.
	 * @return \PDO The connection.
	 */
	public function getPdo(): \PDO
	{
		if ($this->pdo === null) {
			try {
				$this->pdo = new \PDO($this->dsn, $this->username, $this->password, $this->options + [\PDO::ATTR_ERRMODE => \PDO::ERRMODE_EXCEPTION]);
			} catch (\PDOException $e) {
				// Without the PDOException, whose trace holds the DSN and with it, on
				// PostgreSQL, the password; its message says all there is.
				throw new ConfigurationException('bayesian_storage_pdo_connect_failed', $e->getMessage());
			}
		}
		return $this->pdo;
	}

	/**
	 * {@inheritDoc}
	 * @return string The PDO driver name.
	 */
	public function getDriver(): string
	{
		return (string) $this->getPdo()->getAttribute(\PDO::ATTR_DRIVER_NAME);
	}

	/**
	 * {@inheritDoc}
	 * @param string $sql The statement.
	 * @param array<string, int|string> $parameters The values.
	 * @throws StorageException When the statement fails.
	 * @return int The number of rows.
	 */
	public function execute(string $sql, array $parameters = []): int
	{
		return $this->run($sql, $parameters)->rowCount();
	}

	/**
	 * {@inheritDoc}
	 * @param string $sql The statement.
	 * @param array<string, int|string> $parameters The values.
	 * @throws StorageException When the statement fails.
	 * @return list<array<string, mixed>> The rows.
	 */
	public function query(string $sql, array $parameters = []): array
	{
		$statement = $this->run($sql, $parameters);
		$rows = $this->checked(static fn () => $statement->fetchAll(\PDO::FETCH_ASSOC), $statement);
		if ($this->getPdo()->getAttribute(\PDO::ATTR_CASE) === \PDO::CASE_UPPER) {
			// A PDO handed in may be set to change the names of the columns.
			$rows = array_map(static fn (array $row): array => array_change_key_case($row, CASE_LOWER), $rows);
		}
		return $rows;
	}

	/**
	 * Prepares and runs a statement.
	 * @param string $sql The statement.
	 * @param array<string, int|string> $parameters The values; PDO binds each as a string.
	 * @throws StorageException When it fails.
	 * @return \PDOStatement The statement, executed.
	 */
	private function run(string $sql, array $parameters): \PDOStatement
	{
		$pdo = $this->getPdo();
		/** @var \PDOStatement $statement */
		$statement = $this->checked(static fn () => $pdo->prepare($sql), $pdo);
		$this->checked(static fn () => $statement->execute($parameters), $statement);
		return $statement;
	}

	/**
	 * Calls PDO and turns a failure into a {@see StorageException}, whether PDO throws it or,
	 * in the silent error mode, returns false.
	 * @param \Closure $call The call.
	 * @param \PDO|\PDOStatement $source What holds the error when the call returns false.
	 * @throws StorageException When the call fails.
	 * @return mixed What the call returned.
	 */
	private function checked(\Closure $call, \PDO|\PDOStatement $source): mixed
	{
		try {
			$result = $call();
		} catch (\PDOException $e) {
			throw new StorageException('bayesian_storage_statement_failed', $e->getMessage(), $e);
		}
		if ($result === false) {
			[$state, , $message] = $source->errorInfo() + [null, null, null];
			throw new StorageException('bayesian_storage_statement_failed', sprintf('SQLSTATE[%s]: %s', $state ?? 'HY000', $message ?? 'unknown error'));
		}
		return $result;
	}

	/**
	 * {@inheritDoc}
	 * @throws StorageException When one is open already, or the database refuses.
	 */
	public function begin(): void
	{
		$pdo = $this->getPdo();
		$this->checked(static fn () => $pdo->beginTransaction(), $pdo);
		$this->active = true;
	}

	/**
	 * {@inheritDoc}
	 * @throws StorageException When the database refuses.
	 */
	public function commit(): void
	{
		$pdo = $this->getPdo();
		$this->checked(static fn () => $pdo->commit(), $pdo);
		$this->active = false;
	}

	/**
	 * {@inheritDoc}
	 * @throws StorageException When the rollback fails.
	 */
	public function rollBack(): void
	{
		$pdo = $this->getPdo();
		$this->active = false;
		if ($pdo->inTransaction()) {
			$this->checked(static fn () => $pdo->rollBack(), $pdo);
		}
	}

	/**
	 * {@inheritDoc}
	 * @return bool Whether a transaction is to be ended.
	 */
	public function inTransaction(): bool
	{
		return $this->active;
	}
}
