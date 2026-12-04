// SPDX-License-Identifier: MIT
pragma solidity ^0.8.30;

import {Verifier} from "../generated/Verifier.sol";

/// One approved evaluation, one enrolled checkpoint, one provider. Units are
/// local bookkeeping. The approved contract fixes the baseline models and budget.
contract ScorePayout is Verifier {
    uint256 public immutable checkpoint;
    address public immutable provider;
    bytes32 public constant TEST_SET = 0x6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8;
    uint256 public constant MEAN_MODEL = 8238574676588371998993866343311769497686653979170297818692412663469164605021;
    uint256 public constant EXEMPLAR_MODEL =
        15142208762602840172154218172226869703535908475096055012481637961421370038298;
    uint256 public baseline;
    bool public baselinesVerified;
    uint256 public constant RATE = 5;
    uint256 public constant BUDGET = 700;
    bool public settled;
    uint256 public issued;
    mapping(address => uint256) public balanceOf;

    error AlreadySettled();
    error BaselinesAlreadyVerified();
    error BaselinesRequired();
    error InvalidAssignment();
    event Settled(address indexed provider, uint256 score, uint256 units);

    constructor(uint256 enrolledCheckpoint, address assignedProvider) {
        if (assignedProvider == address(0)) revert InvalidAssignment();
        checkpoint = enrolledCheckpoint;
        provider = assignedProvider;
    }

    function checkScore(uint256 model, bytes calldata proof, uint256 score) private view {
        uint256[4] memory statement = [model, uint256(TEST_SET) >> 128, uint256(uint128(uint256(TEST_SET))), score];
        this.verifyProof(proof, statement);
    }

    function certifyBaselines(
        bytes calldata meanProof,
        uint256 meanScore,
        bytes calldata exemplarProof,
        uint256 exemplarScore
    ) external {
        if (baselinesVerified) revert BaselinesAlreadyVerified();
        checkScore(MEAN_MODEL, meanProof, meanScore);
        checkScore(EXEMPLAR_MODEL, exemplarProof, exemplarScore);
        baseline = meanScore > exemplarScore ? meanScore : exemplarScore;
        baselinesVerified = true;
    }

    function submit(bytes calldata proof, uint256 score) external {
        if (settled) revert AlreadySettled();
        if (!baselinesVerified) revert BaselinesRequired();
        checkScore(checkpoint, proof, score);
        uint256 reward = score > baseline ? (score - baseline) * RATE : 0;
        if (reward > BUDGET) reward = BUDGET;
        settled = true;
        issued = reward;
        balanceOf[provider] = reward;
        emit Settled(provider, score, reward);
    }
}
