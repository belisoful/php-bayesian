<?php

/**
 * Writes the model fixtures of a released prado-bayesian version, with the scores that
 * version gives, so the tests can show that this library reads and scores its models the same.
 *
 *     php tests/fixtures/generate.php <prado-bayesian source at the release> <its vendor/autoload.php> <output directory> [redis port]
 *
 * The fixtures are committed; run this only to add a release or a case.  With a Redis port,
 * the per-token Redis models are written too, through a server that may be flushed.
 */
[, $source, $autoload, $out, $redisPort] = $argv + [null, '', '', '', ''];
if (!is_dir($source . '/src') || !is_file($autoload) || $out === '') {
	fwrite(STDERR, "usage: generate.php <source> <autoload.php> <output> [redis port]\n");
	exit(2);
}
$loader = require($autoload);
// Only the release's own classes: a class it does not have must stay missing, not come from
// the checkout the autoloader belongs to.
$loader->setPsr4('Belisoful\\Prado\\', [$source . '/src']);
if (preg_grep('/^Belisoful\\\\Prado\\\\/', array_keys($loader->getClassMap())) !== []) {
	fwrite(STDERR, "the autoloader is optimized: it would load the classes of its own checkout\n");
	exit(1);
}

use Belisoful\Prado\Util\Bayesian\Classifier\TBernoulliNaiveBayes;
use Belisoful\Prado\Util\Bayesian\Classifier\TComplementNaiveBayes;
use Belisoful\Prado\Util\Bayesian\Classifier\TMultinomialNaiveBayes;
use Belisoful\Prado\Util\Bayesian\Classifier\TNaiveBayesClassifier;
use Belisoful\Prado\Util\Bayesian\Storage\TFileBayesianStorage;
use Belisoful\Prado\Util\Bayesian\Storage\TRedisBayesianStorage;
use Belisoful\Prado\Util\Bayesian\Storage\TSqlBayesianStorage;
use Belisoful\Prado\Util\Bayesian\TBayesianTagger;
use Belisoful\Prado\Util\Bayesian\Tokenizer\TBayesianTokenizerChain;
use Belisoful\Prado\Util\Bayesian\Tokenizer\TNGramTokenizer;
use Belisoful\Prado\Util\Bayesian\Tokenizer\TRegexTokenizer;
use Belisoful\Prado\Util\Bayesian\Tokenizer\TWordTokenizer;

$file = (new ReflectionClass(TNaiveBayesClassifier::class))->getFileName();
if (!str_starts_with((string) realpath((string) $file), (string) realpath($source))) {
	fwrite(STDERR, "loaded {$file}, which is not the given release\n");
	exit(1);
}

$long = str_repeat('longtoken', 30);
$training = [
	['spam', 'Buy cheap pills now! Cheap, cheap offers at http://pills.example'],
	['spam', 'You have WON a prize. Claim your free money now 100 200'],
	['spam', "Free money, free prize {$long}"],
	['ham', 'Lunch at noon tomorrow? The café near the office is good'],
	['ham', 'The meeting notes are attached; see you tomorrow'],
	['ham', 'Can you review the release notes before the meeting'],
	['ham', 'Übergabe im Büro: das Protokoll ist 完成 im Anhang'],
	['2024', 'Quarterly report for the office: 100 pages, money spent and money saved'],
	['2024', 'Annual report draft, see the attached notes'],
];
$documents = [
	'free cheap money',
	'see you at the office for lunch tomorrow',
	'the annual money report is attached',
	'café Büro 完成',
	"prize {$long}",
	'words that were never seen',
	'100',
	'',
];
$tokenizers = [
	'word' => static fn () => new TWordTokenizer(),
	'word-configured' => static function () {
		$tokenizer = new TWordTokenizer();
		$tokenizer->setMinLength(4);
		$tokenizer->setStopWords(['the', 'that', 'were']);
		return $tokenizer;
	},
	'ngram-characters' => static function () {
		$tokenizer = new TNGramTokenizer();
		$tokenizer->setN(3);
		$tokenizer->setCharacters(true);
		return $tokenizer;
	},
	'ngram-words' => static function () {
		$tokenizer = new TNGramTokenizer();
		$tokenizer->setN(2);
		$tokenizer->setCharacters(false);
		return $tokenizer;
	},
	'regex' => static function () {
		$tokenizer = new TRegexTokenizer();
		$tokenizer->setPattern('/[\p{L}]{2,}/u');
		$tokenizer->setLowercase(true);
		return $tokenizer;
	},
	'chain' => static function () {
		$chain = new TBayesianTokenizerChain();
		$chain->addTokenizer(new TWordTokenizer());
		$grams = new TNGramTokenizer();
		$grams->setN(2);
		$chain->addTokenizer($grams);
		return $chain;
	},
];
$kinds = [
	'naive-bayes' => TNaiveBayesClassifier::class,
	'multinomial-naive-bayes' => TMultinomialNaiveBayes::class,
	'bernoulli-naive-bayes' => TBernoulliNaiveBayes::class,
	'complement-naive-bayes' => TComplementNaiveBayes::class,
];

@mkdir($out . '/payload', 0o777, true);
$file = new TFileBayesianStorage();
$file->setDirectory($out . '/payload');
@unlink($database = $out . '/models.sqlite');
$sql = null;
if (method_exists(TSqlBayesianStorage::class, 'setMode')) {
	$sql = new TSqlBayesianStorage();
	$sql->setConnectionString('sqlite:' . $database);
	$sql->setMode('token');
}
$redis = null;
if ($redisPort !== '') {
	$redis = new TRedisBayesianStorage();
	$redis->setPort((int) $redisPort);
	$redis->setMode('token');
	$redis->setKeyPrefix('fixture:');
	$redis->setIndexKey('fixture-index');
	$redis->getRedis()->flushDB();
}

$scores = static function (TNaiveBayesClassifier $classifier) use ($documents): array {
	$rows = [];
	foreach ($documents as $document) {
		// Lists of pairs: a category named "2024" is an integer key in PHP and in JSON it is not.
		$pairs = [];
		foreach ($classifier->score($document) as $category => $score) {
			$pairs[] = [(string) $category, $score];
		}
		$rows[] = ['document' => $document, 'class' => $classifier->classify($document), 'scores' => $pairs];
	}
	return $rows;
};

$expected = [];
foreach ($kinds as $kind => $class) {
	foreach ($tokenizers as $tokenizerName => $tokenizer) {
		$name = $kind . '.' . $tokenizerName;
		$classifier = new $class();
		$classifier->setTokenizer($tokenizer());
		if ($tokenizerName === 'word-configured') {
			$classifier->setAlpha(0.35);
			$classifier->setUseTfidf(false);
			$classifier->setSpamCategory('2024');
		}
		$classifier->setName($name);
		foreach ($training as [$category, $document]) {
			$classifier->trainOne($category, $document);
		}
		if ($tokenizerName === 'chain' && method_exists($classifier, 'calibrate')) {
			$heldOut = new \Belisoful\Prado\Util\Bayesian\TBayesianTrainingSet();
			$heldOut->add('spam', 'cheap money prize');
			$heldOut->add('ham', 'the office meeting');
			$heldOut->add('ham', 'money report');
			$heldOut->add('2024', 'the annual report');
			$classifier->calibrate($heldOut);
		}
		$classifier->setStorage($file);
		$classifier->save();
		$entry = ['kind' => $kind, 'tokenizer' => $tokenizerName, 'alpha' => $classifier->getAlpha(), 'documents' => $scores($classifier)];
		foreach (['sql' => $sql, 'redis' => $redis] as $backend => $storage) {
			// Two tokenizers are enough here: the tokenizer state is the same in every storage.
			if ($storage !== null && in_array($tokenizerName, ['word-configured', 'chain'], true)) {
				$classifier->setStorage($storage);
				$classifier->save();
				$reader = new $class();
				$reader->setStorage($storage);
				$reader->load($name);
				$entry[$backend] = $scores($reader);
			}
		}
		$expected[$name] = $entry;
	}
}

$result = ['training' => $training, 'models' => $expected];
if (class_exists(TBayesianTagger::class)) {
	$tagger = new TBayesianTagger();
	$tagger->getClassifier()->setName('tagger');
	foreach ([['news', 'sport'], ['news'], ['sport'], [], ['money', 'news']] as $index => $labels) {
		$tagger->train($labels, $training[$index][1]);
	}
	$tagger->calibrate([[['news'], 'cheap pills'], [['sport'], 'free prize'], [[], 'lunch at noon'], [['money'], 'the meeting notes']]);
	$tagger->getClassifier()->setStorage($file);
	$tagger->getClassifier()->save();
	foreach ($documents as $document) {
		$result['tagger'][] = ['document' => $document, 'probabilities' => $tagger->probabilities($document), 'tags' => $tagger->tag($document)];
	}
}
if ($redis !== null) {
	$dump = [];
	$client = $redis->getRedis();
	foreach ($client->keys('*') as $key) {
		switch ($client->type($key)) {
			case \Redis::REDIS_STRING:
				$dump[$key] = ['string', $client->get($key)];
				break;
			case \Redis::REDIS_SET:
				$members = $client->sMembers($key);
				sort($members, SORT_STRING);
				$dump[$key] = ['set', $members];
				break;
			case \Redis::REDIS_HASH:
				$fields = [];
				foreach ($client->hGetAll($key) as $field => $value) {
					$fields[] = [(string) $field, $value];
				}
				$dump[$key] = ['hash', $fields];
				break;
			default:
				throw new RuntimeException("no way to dump {$key}");
		}
	}
	ksort($dump, SORT_STRING);
	file_put_contents($out . '/redis.json', json_encode($dump, JSON_THROW_ON_ERROR | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT) . "\n");
}
// The shortest form that reads back as the same float.
ini_set('serialize_precision', '-1');
file_put_contents($out . '/expected.json', json_encode($result, JSON_THROW_ON_ERROR | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT | JSON_PRESERVE_ZERO_FRACTION) . "\n");
printf("%d models written to %s\n", count($expected), $out);
