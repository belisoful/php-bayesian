<?php

namespace Belisoful\Bayesian\Test\Support;

use Belisoful\Bayesian\Storage\Sql\PdoConnection;

/**
 * A connection that records what the storage does with it and fails where a test says so.
 */
class ObservedConnection extends PdoConnection
{
	/** @var string[] The statements, in order. */
	public array $statements = [];

	public int $commits = 0;

	public int $rollBacks = 0;

	/** Whether to throw once the database has committed, as an event handler might. */
	public bool $throwAfterCommit = false;

	/** How many commits to refuse as a deadlock. */
	public int $deadlocks = 0;

	/** @var ?\Closure(string): bool Says which statements to refuse. */
	public ?\Closure $refuse = null;

	public function __construct(public readonly string $dsn)
	{
		parent::__construct($dsn);
	}

	public function execute(string $sql, array $parameters = []): int
	{
		$this->observe($sql);
		return parent::execute($sql, $parameters);
	}

	public function query(string $sql, array $parameters = []): array
	{
		$this->observe($sql);
		return parent::query($sql, $parameters);
	}

	private function observe(string $sql): void
	{
		$this->statements[] = $sql;
		if ($this->refuse !== null && ($this->refuse)($sql)) {
			throw new \RuntimeException('disk full');
		}
	}

	public function commit(): void
	{
		if ($this->deadlocks > 0) {
			$this->deadlocks--;
			throw new \RuntimeException('SQLSTATE[40001]: Serialization failure: deadlock');
		}
		parent::commit();
		$this->commits++;
		if ($this->throwAfterCommit) {
			throw new \RuntimeException('after commit');
		}
	}

	public function rollBack(): void
	{
		$this->rollBacks++;
		parent::rollBack();
	}
}
