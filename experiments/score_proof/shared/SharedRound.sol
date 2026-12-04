// SPDX-License-Identifier: MIT
pragma solidity ^0.8.30;

interface IShardProof {
    function verifyProof(bytes calldata proof, uint256[2] calldata inputs) external view;
}

interface IMergeProof {
    function verifyProof(bytes calldata proof, uint256[3] calldata inputs) external view;
}

interface IEvaluationProof {
    function verifyProof(bytes calldata proof, uint256[4] calldata inputs) external view;
}

/// A single authorized round. Each immutable verifier address is chosen at deployment.
contract SharedRound {
    uint256 public constant BASE = 15142208762602840172154218172226869703535908475096055012481637961421370038298;
    bytes32 public constant TEST_SET = 0x6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8;
    uint256 public constant MAX_PER_WORKER = 350;
    address[2] public workers;
    IShardProof[2] public shardVerifiers;
    IMergeProof public immutable mergeVerifier;
    IEvaluationProof public immutable scoreVerifier;
    uint256[2] public updates;
    bool[2] public received;
    bool public settled;
    uint256 public mergedModel;
    uint256 public startingScore;
    uint256 public endingScore;
    uint256 public totalSupply;
    mapping(address => uint256) public balanceOf;

    event ShardAccepted(uint256 indexed slot, address indexed worker, uint256 update);
    event Transfer(address indexed from, address indexed to, uint256 amount);
    event RoundSettled(uint256 merged, uint256 previousScore, uint256 mergedScore, uint256 perWorker);
    error InvalidAssignment();
    error WrongWorker();
    error DuplicateShard();
    error MissingShard();
    error AlreadySettled();

    constructor(address[2] memory enrolled, address[2] memory shardKeys, address mergeKey, address scoreKey) {
        if (
            enrolled[0] == enrolled[1] || shardKeys[0] == shardKeys[1] || mergeKey.code.length == 0
                || scoreKey.code.length == 0
        ) revert InvalidAssignment();
        for (uint256 i; i < 2; ++i) {
            if (enrolled[i] == address(0) || shardKeys[i].code.length == 0) revert InvalidAssignment();
            workers[i] = enrolled[i];
            shardVerifiers[i] = IShardProof(shardKeys[i]);
        }
        mergeVerifier = IMergeProof(mergeKey);
        scoreVerifier = IEvaluationProof(scoreKey);
    }

    function submitShard(uint256 slot, uint256 update, bytes calldata proof) public virtual {
        if (slot > 1 || msg.sender != workers[slot]) revert WrongWorker();
        if (received[slot]) revert DuplicateShard();
        shardVerifiers[slot].verifyProof(proof, [BASE, update]);
        received[slot] = true;
        updates[slot] = update;
        emit ShardAccepted(slot, msg.sender, update);
    }

    function checkScore(uint256 model, uint256 score, bytes calldata proof) private view {
        scoreVerifier.verifyProof(proof, [model, uint256(TEST_SET) >> 128, uint256(uint128(uint256(TEST_SET))), score]);
    }

    function settle(
        uint256 merged,
        bytes calldata mergeProof,
        uint256 oldScore,
        bytes calldata oldProof,
        uint256 newScore,
        bytes calldata newProof
    ) public virtual {
        if (settled) revert AlreadySettled();
        if (!received[0] || !received[1]) revert MissingShard();
        mergeVerifier.verifyProof(mergeProof, [updates[0], updates[1], merged]);
        checkScore(BASE, oldScore, oldProof);
        checkScore(merged, newScore, newProof);
        uint256 share = newScore > oldScore ? newScore - oldScore : 0;
        if (share > MAX_PER_WORKER) share = MAX_PER_WORKER;
        settled = true;
        mergedModel = merged;
        startingScore = oldScore;
        endingScore = newScore;
        totalSupply = 2 * share;
        for (uint256 i; i < 2; ++i) {
            balanceOf[workers[i]] += share;
            emit Transfer(address(0), workers[i], share);
        }
        emit RoundSettled(merged, oldScore, newScore, share);
    }

    function transfer(address recipient, uint256 amount) public virtual returns (bool) {
        require(recipient != address(0));
        balanceOf[msg.sender] -= amount;
        balanceOf[recipient] += amount;
        emit Transfer(msg.sender, recipient, amount);
        return true;
    }
}
