<?php

namespace Belisoful\Bayesian\Test\Support;

/**
 * A client that lets a test act right before one of the storage's scripts or transactions runs,
 * where another process might.
 */
class InterposedRedis extends \Redis
{
	/** @var ?\Closure(): void Run once, before the next script. */
	public ?\Closure $beforeScript = null;

	/** @var ?\Closure(): void Run once, before the next transaction is executed. */
	public ?\Closure $beforeExec = null;

	/** How many scripts were sent. */
	public int $scripts = 0;

	/** @param array<int, mixed> $args */
	public function eval(string $script, array $args = [], int $num_keys = 0): mixed
	{
		$this->scripts++;
		$act = $this->beforeScript;
		$this->beforeScript = null;
		if ($act !== null) {
			$act();
		}
		return parent::eval($script, $args, $num_keys);
	}

	public function exec(): \Redis|array|false
	{
		$act = $this->beforeExec;
		$this->beforeExec = null;
		if ($act !== null) {
			$act();
		}
		return parent::exec();
	}
}
