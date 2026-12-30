<?php

namespace Belisoful\Bayesian\Test\Unit\Storage;

use Belisoful\Bayesian\Exception\ConfigurationException;
use Belisoful\Bayesian\Exception\InvalidValueException;
use Belisoful\Bayesian\Exception\StorageException;
use Belisoful\Bayesian\Storage\FileStorage;
use PHPUnit\Framework\TestCase;

class FileStorageTest extends TestCase
{
	private string $dir;

	protected function setUp(): void
	{
		$this->dir = sys_get_temp_dir() . '/bayesian-test-' . uniqid('', true);
	}

	protected function tearDown(): void
	{
		if (is_dir($this->dir)) {
			foreach (glob($this->dir . '/*') ?: [] as $file) {
				if (is_dir($file)) {
					@chmod($file, 0o755);
					foreach (glob($file . '/*') ?: [] as $inner) {
						@unlink($inner);
					}
					@rmdir($file);
				} else {
					@unlink($file);
				}
			}
			@rmdir($this->dir);
		}
	}

	public function testSaveAndLoadRoundTrip()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('model', ['spam' => 1, 'ham' => 2]);
		self::assertTrue($storage->exists('model'));
		self::assertSame(['spam' => 1, 'ham' => 2], $storage->load('model'));
	}

	public function testLoadReturnsNullForMissingModel()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		self::assertNull($storage->load('missing'));
	}

	public function testExistsReturnsFalseForMissingModel()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		self::assertFalse($storage->exists('missing'));
	}

	public function testDeleteRemovesFile()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('model', ['x' => 1]);
		$storage->delete('model');
		self::assertFalse($storage->exists('model'));
	}

	public function testListReturnsAllModelNames()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('aaa', []);
		$storage->save('bbb', []);
		$storage->save('ccc', []);
		self::assertSame(['aaa', 'bbb', 'ccc'], $storage->list());
	}

	public function testListSortsRatherThanReturningDirectoryOrder()
	{
		// Directory order is filesystem-dependent; list() must sort regardless of save order.
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('zeta', []);
		$storage->save('alpha', []);
		$storage->save('mid', []);
		self::assertSame(['alpha', 'mid', 'zeta'], $storage->list());
	}

	public function testListSkipsTempFilesAndKeepsDotTmpModels()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('good', []);
		// A stray in-progress temp file (dotfile with a random suffix) is never listed ...
		file_put_contents($this->dir . '/.good.json.Ab12Cd', '{}');
		// ... while a model whose name happens to end in '.tmp' is a real model.
		$storage->save('bad.tmp', ['a' => 1]);
		self::assertSame(['bad.tmp', 'good'], $storage->list());
		self::assertTrue($storage->exists('bad.tmp'));
	}

	public function testSaveLeavesNoTempFilesBehind()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('m', ['a' => 1]);
		$storage->save('m', ['a' => 2]);
		$entries = array_values(array_diff(scandir($this->dir) ?: [], ['.', '..']));
		self::assertSame(['m.json'], $entries);
		self::assertSame(['a' => 2], $storage->load('m'));
	}

	public function testEmptyDirectoryIsTreatedAsUnset()
	{
		$storage = new FileStorage();
		$storage->setDirectory('');
		self::assertFalse($storage->exists('x'));
		self::assertNull($storage->load('x'));
		self::assertSame([], $storage->list());
		$storage->delete('x');
		$this->expectException(ConfigurationException::class);
		$storage->save('x', []);
	}

	public function testSaveThrowsWhenDirectoryUnset()
	{
		$storage = new FileStorage();
		$this->expectException(ConfigurationException::class);
		$storage->save('model', []);
	}

	public function testSaveCreatesMissingDirectory()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('model', ['k' => 'v']);
		self::assertDirectoryExists($this->dir);
	}

	public function testGetDirectoryReturnsSetValue()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		self::assertSame($this->dir, $storage->getDirectory());
	}

	public function testListReturnsEmptyForNullDirectory()
	{
		$storage = new FileStorage();
		self::assertSame([], $storage->list());
	}

	public function testSaveRejectsPathTraversalName()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$this->expectException(InvalidValueException::class);
		$storage->save('../escape', ['x' => 1]);
	}

	public function testTraversalNameDoesNotEscapeDirectory()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$sentinel = sys_get_temp_dir() . '/bayesian-escape-' . uniqid('', true) . '.json';
		try {
			$storage->save('../' . basename($sentinel, '.json'), ['x' => 1]);
		} catch (InvalidValueException $e) {
			// expected
		}
		self::assertFileDoesNotExist($sentinel, 'A traversal name must not write outside the storage directory.');
	}

	public function testLoadRejectsPathTraversalName()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$this->expectException(InvalidValueException::class);
		$storage->load('../../etc/passwd');
	}

	public function testSaveWithInvalidUtf8PayloadThrowsEncodeFailed()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		try {
			$storage->save('bad', ['token' => "caf\xE9"]);
			self::fail('expected exception');
		} catch (StorageException $e) {
			self::assertSame('bayesian_storage_encode_failed', $e->getErrorCode());
		}
		self::assertFalse($storage->exists('bad'), 'nothing is written when encoding fails');
		self::assertSame([], glob($this->dir . '/.*.json.*') ?: [], 'no temp file is left behind');
	}

	public function testLoadReturnsNullForMissingAndCorruptFiles()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('good', ['a' => 1]);
		self::assertNull($storage->load('absent'));
		file_put_contents($this->dir . '/broken.json', '{not json');
		self::assertNull($storage->load('broken'));
		file_put_contents($this->dir . '/scalar.json', '"a string"');
		self::assertNull($storage->load('scalar'));
		self::assertSame(['a' => 1], $storage->load('good'));
	}

	public function testSaveThrowsWhenDirectoryIsNotWritable()
	{
		if (function_exists('posix_geteuid') && posix_geteuid() === 0) {
			self::markTestSkipped('root bypasses directory permissions');
		}
		$dir = $this->dir . '/readonly';
		mkdir($dir, 0o755, true);
		chmod($dir, 0o500);
		if (is_writable($dir)) {
			chmod($dir, 0o755);
			self::markTestSkipped('the filesystem does not enforce the directory mode');
		}
		$storage = new FileStorage();
		$storage->setDirectory($dir);
		try {
			$storage->save('m', ['a' => 1]);
			self::fail('expected exception');
		} catch (ConfigurationException $e) {
			self::assertSame('bayesian_storage_directory_unwritable', $e->getErrorCode());
		} finally {
			chmod($dir, 0o755);
		}
	}

	public function testSaveThrowsWhenDirectoryCannotBeCreated()
	{
		// A child path of a regular file can never be a directory.
		mkdir($this->dir, 0o755, true);
		$file = $this->dir . '/plain-file';
		file_put_contents($file, 'x');
		$storage = new FileStorage();
		$storage->setDirectory($file . '/sub');
		try {
			$storage->save('m', ['a' => 1]);
			self::fail('expected exception');
		} catch (ConfigurationException $e) {
			self::assertSame('bayesian_storage_directory_unwritable', $e->getErrorCode());
		}
	}

	public function testSaveThrowsWhenTheModelPathIsADirectory()
	{
		// rename() into an existing directory fails; the temp file must not be left behind.
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		mkdir($this->dir . '/blocked.json', 0o755, true);
		try {
			$storage->save('blocked', ['a' => 1]);
			self::fail('expected exception');
		} catch (StorageException $e) {
			self::assertSame('bayesian_storage_save_failed', $e->getErrorCode());
		}
		$entries = array_values(array_diff(scandir($this->dir) ?: [], ['.', '..']));
		self::assertSame(['blocked.json'], $entries);
		rmdir($this->dir . '/blocked.json');
	}

	public function testLoadReturnsNullWhenTheFileCannotBeRead()
	{
		if (function_exists('posix_geteuid') && posix_geteuid() === 0) {
			self::markTestSkipped('root bypasses file permissions');
		}
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		$storage->save('locked', ['a' => 1]);
		$path = $this->dir . '/locked.json';
		chmod($path, 0o000);
		if (is_readable($path)) {
			chmod($path, 0o644);
			self::markTestSkipped('the filesystem does not enforce the file mode');
		}
		try {
			self::assertTrue($storage->exists('locked'));
			self::assertNull($storage->load('locked'));
		} finally {
			chmod($path, 0o644);
		}
	}
	public function testNamesStartingWithADotAreRejected()
	{
		// A dotfile model would be saved but never listed (glob skips dotfiles), and the
		// in-progress temp files are dotfiles by design.
		$storage = new FileStorage();
		$storage->setDirectory($this->dir);
		foreach (['.hidden', '.', '..'] as $name) {
			try {
				$storage->save($name, ['x' => 1]);
				self::fail("expected {$name} to be rejected");
			} catch (InvalidValueException $e) {
				self::assertSame('bayesian_storage_name_invalid', $e->getErrorCode());
			}
		}
		self::assertSame([], $storage->list());
		// A dot inside the name is fine.
		$storage->save('v1.2', ['x' => 1]);
		self::assertSame(['v1.2'], $storage->list());
	}

	public function testFileAndDirectoryModesAreConfigurable()
	{
		if (function_exists('posix_geteuid') && posix_geteuid() === 0) {
			self::markTestSkipped('root ignores modes');
		}
		if (DIRECTORY_SEPARATOR === '\\') {
			self::markTestSkipped('Windows has no POSIX file modes');
		}
		$storage = new FileStorage();
		self::assertSame(0o644, $storage->getFileMode());
		self::assertSame(0o755, $storage->getDirectoryMode());
		$storage->setDirectory($this->dir . '/private');
		$storage->setFileMode(0o600);
		$storage->setDirectoryMode(0o700);
		$storage->save('m', ['a' => 1]);
		clearstatcache();
		self::assertSame(0o600, fileperms($this->dir . '/private/m.json') & 0o777, 'the model file gets the configured mode');
		self::assertSame(0o700, fileperms($this->dir . '/private') & 0o777, 'the created directory gets the configured mode');
		self::assertSame(['a' => 1], $storage->load('m'));
		// The setters accept the octal string form PRADO configuration passes through.
		$storage->setFileMode('0640');
		self::assertSame(0o640, $storage->getFileMode());
		$storage->setDirectoryMode('0750');
		self::assertSame(0o750, $storage->getDirectoryMode());
		$storage->save('m', ['a' => 2]);
		clearstatcache();
		self::assertSame(0o640, fileperms($this->dir . '/private/m.json') & 0o777, 'a re-save applies the current mode');
		chmod($this->dir . '/private', 0o755);
	}

	public function testListReadsADirectoryWhoseNameIsAPattern()
	{
		$storage = new FileStorage();
		$storage->setDirectory($this->dir . '/app[1]');
		foreach (['b', '10', '9', 'C'] as $name) {
			$storage->save($name, ['a' => 1]);
		}
		file_put_contents($this->dir . '/app[1]/.hidden.json', '{}');
		self::assertSame(['10', '9', 'C', 'b'], $storage->list());
		foreach ($storage->list() as $name) {
			$storage->delete($name);
		}
		unlink($this->dir . '/app[1]/.hidden.json');
		rmdir($this->dir . '/app[1]');
	}
}
