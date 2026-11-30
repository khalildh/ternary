// SPDX-License-Identifier: MIT
pragma solidity ^0.8.30;

import {ScorePayout} from "../contracts/ScorePayout.sol";

interface Vm {
    function readFile(string calldata) external view returns (string memory);
    function parseJsonBytes(string calldata, string calldata) external pure returns (bytes memory);
    function expectRevert() external;
    function expectRevert(bytes4) external;
}

contract ScorePayoutTest {
    Vm constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));
    address constant TRAINER = address(0x1234);
    uint256 constant MODEL = 15502934742296605415207026672598754387856289829308390006071057862330310397711;
    ScorePayout payout;
    bytes proof;
    bytes meanProof;
    bytes exemplarProof;

    function setUp() public {
        payout = new ScorePayout(MODEL, TRAINER);
        meanProof = vm.parseJsonBytes(vm.readFile("generated/mean.json"), ".proof");
        exemplarProof = vm.parseJsonBytes(vm.readFile("generated/exemplars.json"), ".proof");
        payout.certifyBaselines(meanProof, 1605, exemplarProof, 1386);
        proof = vm.parseJsonBytes(vm.readFile("generated/receipt.json"), ".proof");
    }

    function testBaselineMustBeProvenBeforePayment() public {
        ScorePayout fresh = new ScorePayout(MODEL, TRAINER);
        vm.expectRevert(ScorePayout.BaselinesRequired.selector);
        fresh.submit(proof, 1686);
        vm.expectRevert();
        fresh.certifyBaselines(meanProof, 1000, exemplarProof, 1386);
        require(!fresh.baselinesVerified());
        fresh.certifyBaselines(meanProof, 1605, exemplarProof, 1386);
        require(fresh.baseline() == 1605);
        vm.expectRevert(ScorePayout.BaselinesAlreadyVerified.selector);
        fresh.certifyBaselines(meanProof, 1605, exemplarProof, 1386);
    }

    function testValidWeakerModelEarnsZero() public {
        ScorePayout weak = new ScorePayout(payout.EXEMPLAR_MODEL(), TRAINER);
        weak.certifyBaselines(meanProof, 1605, exemplarProof, 1386);
        weak.submit(exemplarProof, 1386);
        require(weak.settled() && weak.issued() == 0);
    }

    function testRelayerPaysTrainerOnce() public {
        payout.submit(proof, 1686);
        require(payout.settled() && payout.issued() == 405);
        require(payout.balanceOf(TRAINER) == 405 && payout.balanceOf(address(this)) == 0);
        vm.expectRevert(ScorePayout.AlreadySettled.selector);
        payout.submit(proof, 1686);
    }

    function testInflatedScoreCannotCollect() public {
        vm.expectRevert();
        payout.submit(proof, 1786);
        require(!payout.settled() && payout.issued() == 0);
    }

    function testChangedCheckpointCannotCollect() public {
        ScorePayout different = new ScorePayout(MODEL + 1, TRAINER);
        different.certifyBaselines(meanProof, 1605, exemplarProof, 1386);
        vm.expectRevert();
        different.submit(proof, 1686);
        require(!different.settled() && different.issued() == 0);
    }

    function testDifferentTestSetFails() public {
        uint256 d = uint256(payout.TEST_SET());
        uint256[4] memory inputs = [MODEL, d >> 128, uint256(uint128(d)) ^ 1, uint256(1686)];
        vm.expectRevert();
        payout.verifyProof(proof, inputs);
    }

    function testTamperedProofCannotCollect() public {
        bytes memory changed = proof;
        changed[changed.length - 1] ^= bytes1(uint8(1));
        vm.expectRevert();
        payout.submit(changed, 1686);
        require(!payout.settled() && payout.issued() == 0);
    }
}
