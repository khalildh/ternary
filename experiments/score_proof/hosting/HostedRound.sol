// SPDX-License-Identifier: MIT
pragma solidity ^0.8.30;

import {SharedRound} from "../shared/SharedRound.sol";

interface IChunkProof {
    function verifyProof(bytes calldata proof, uint256[18] calldata input) external view;
}

/// One approved host slot. Ordinary positive token transfers each contribute
/// one existing unit. The daily rate is one unit, fully reserved at activation.
contract HostedRound is SharedRound {
    uint256 public constant DAYS_PER_LEASE = 30;
    uint256 public constant TRANSFER_FEE = 1;
    address public immutable host;
    IChunkProof public immutable chunkVerifier;
    bytes32[5] public receiptDigest;
    uint256 public availableFees;
    uint256 public reservedFees;
    uint256 public hostingPaid;
    uint256 public leaseId;
    uint256 public startTime;
    uint256 public paidDays;
    bool public active;

    struct Challenge {
        uint256 target;
        bytes32 seed;
    }
    mapping(uint256 => mapping(uint256 => Challenge)) public challenges;

    error BadHost();
    error BadLease();
    error BudgetTooSmall();
    error WrongDay();
    error AlreadyOpened();
    error SeedUnavailable();
    error AlreadyPaid();
    error BadPayload();
    event LeaseStarted(uint256 indexed lease, address indexed host, uint256 startTime);
    event ChallengeOpened(uint256 indexed lease, uint256 indexed day, uint256 target);
    event HostPaid(uint256 indexed lease, uint256 indexed day, uint256 chunk, uint256 receipt);
    event LeaseClosed(uint256 indexed lease, uint256 unused);

    constructor(
        address[2] memory enrolled,
        address[2] memory shardKeys,
        address mergeKey,
        address scoreKey,
        address chunkKey,
        address enrolledHost
    ) SharedRound(enrolled, shardKeys, mergeKey, scoreKey) {
        if (enrolledHost == address(0) || chunkKey.code.length == 0) revert BadHost();
        host = enrolledHost;
        chunkVerifier = IChunkProof(chunkKey);
    }

    function submitShard(uint256 slot, uint256 update, bytes calldata proof) public override {
        super.submitShard(slot, update, proof);
        receiptDigest[slot] = sha256(proof);
    }

    function settle(
        uint256 merged,
        bytes calldata mergeProof,
        uint256 oldScore,
        bytes calldata oldProof,
        uint256 newScore,
        bytes calldata newProof
    ) public override {
        super.settle(merged, mergeProof, oldScore, oldProof, newScore, newProof);
        receiptDigest[2] = sha256(mergeProof);
        receiptDigest[3] = sha256(oldProof);
        receiptDigest[4] = sha256(newProof);
    }

    function transfer(address recipient, uint256 amount) public override returns (bool) {
        require(recipient != address(this));
        super.transfer(recipient, amount);
        if (amount != 0) {
            balanceOf[msg.sender] -= TRANSFER_FEE;
            balanceOf[address(this)] += TRANSFER_FEE;
            availableFees += TRANSFER_FEE;
            emit Transfer(msg.sender, address(this), TRANSFER_FEE);
        }
        return true;
    }

    function startLease() external {
        if (msg.sender != host) revert BadHost();
        if (!settled || active) revert BadLease();
        if (availableFees < DAYS_PER_LEASE) revert BudgetTooSmall();
        availableFees -= DAYS_PER_LEASE;
        reservedFees = DAYS_PER_LEASE;
        startTime = block.timestamp;
        paidDays = 0;
        active = true;
        emit LeaseStarted(++leaseId, host, startTime);
    }

    function checkDay(uint256 id, uint256 day) private view returns (uint256 sinceStart) {
        if (!active || id != leaseId) revert BadLease();
        sinceStart = block.timestamp - startTime;
        if (day >= DAYS_PER_LEASE || sinceStart / 1 days != day) revert WrongDay();
    }

    // The first opener sets the target before its hash exists. No rerolls.
    function openChallenge(uint256 id, uint256 day) external {
        uint256 elapsed = checkDay(id, day);
        if (elapsed % 1 days >= 12 hours) revert WrongDay();
        Challenge storage c = challenges[id][day];
        if (c.target != 0) revert AlreadyOpened();
        c.target = block.number + 2;
        emit ChallengeOpened(id, day, c.target);
    }

    function seedFor(Challenge storage c) private view returns (bytes32 seed) {
        if (c.target == 0) revert SeedUnavailable();
        seed = c.seed;
        if (seed == bytes32(0)) seed = blockhash(c.target);
        if (seed == bytes32(0)) revert SeedUnavailable();
    }

    // Anyone can preserve the chosen seed before the 256-block blockhash
    // history expires, allowing later responses through this day's deadline.
    function pinSeed(uint256 id, uint256 day) external {
        checkDay(id, day);
        Challenge storage c = challenges[id][day];
        c.seed = seedFor(c);
    }

    function selection(uint256 id, uint256 day) public view returns (uint256 chunk, uint256 receipt) {
        checkDay(id, day);
        bytes32 seed = seedFor(challenges[id][day]);
        uint256 draw = uint256(keccak256(abi.encode(block.chainid, address(this), id, day, seed)));
        return (draw % 10, (draw >> 128) % 5);
    }

    function respond(uint256 id, uint256 day, bytes calldata chunk, bytes calldata opening, bytes calldata receipt)
        external
    {
        if (msg.sender != host) revert BadHost();
        (uint256 idx, uint256 receiptIdx) = selection(id, day);
        uint256 bit = 1 << day;
        if (paidDays & bit != 0) revert AlreadyPaid();
        if (chunk.length != 256 || sha256(receipt) != receiptDigest[receiptIdx]) revert BadPayload();
        uint256[18] memory inputs;
        inputs[0] = mergedModel;
        inputs[1] = idx;
        for (uint256 i; i < 16; ++i) {
            inputs[i + 2] = uint128(bytes16(chunk[i * 16:(i + 1) * 16]));
        }
        chunkVerifier.verifyProof(opening, inputs);
        paidDays |= bit;
        reservedFees -= 1;
        balanceOf[address(this)] -= 1;
        balanceOf[host] += 1;
        hostingPaid += 1;
        emit Transfer(address(this), host, 1);
        emit HostPaid(id, day, idx, receiptIdx);
    }

    function closeLease(uint256 id) external {
        if (!active || id != leaseId || block.timestamp < startTime + DAYS_PER_LEASE * 1 days) revert BadLease();
        active = false;
        uint256 unused = reservedFees;
        availableFees += unused;
        reservedFees = 0;
        emit LeaseClosed(id, unused);
    }
}
